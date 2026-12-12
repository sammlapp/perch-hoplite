"""Audio roots: locating audio files for the recordings in a Hoplite DB.

A recording's `filename` is a relative, POSIX-style path. Its audio lives at
`base_path + '/' + filename`, where `base_path` is the one stored for the
recording's project (the deployment's `project` equals the `dataset_name` of an
entry in the `audio_sources` DB metadata, written when embedding).

Because `base_path` is a plain string (a local directory or a URI such as
`gs://bucket/audio`), relocating audio (a moved folder, a new machine, local
disk -> cloud bucket) is a prefix replacement; see `update_audio_root`. All
deployments of a project move together.

Paths are treated as opaque strings and are never passed through `os.path` or
`pathlib`, which would mangle URIs like `gs://...` into `gs:/...`.
"""

from collections.abc import Sequence
import dataclasses

from etils import epath
from ml_collections import config_dict
from perch_hoplite.db import datatypes
from perch_hoplite.db import interface

AUDIO_SOURCES_KEY = 'audio_sources'


def normalize_root(root: str) -> str:
  """Strips trailing slashes from a root, keeping a bare '/' intact."""
  root = str(root)
  stripped = root.rstrip('/')
  if not stripped and root.startswith('/'):
    return '/'
  return stripped


def validate_filename(filename: str) -> None:
  """Raises ValueError unless `filename` is a relative POSIX-style path."""
  if (
      filename.startswith('/')
      or '://' in filename
      or '\\' in filename
      or (len(filename) > 1 and filename[1] == ':')  # Windows drive letter.
  ):
    raise ValueError(
        f'Recording filename must be a relative POSIX-style path (the audio'
        f' root is stored on the deployment), but got {filename!r}.'
    )


def join_root(root: str, filename: str) -> str:
  """Returns the full location of `filename` under `root`."""
  validate_filename(filename)
  root = normalize_root(root)
  return root + '/' + filename if root != '/' else '/' + filename


def get_audio_roots(db: interface.HopliteDBInterface) -> dict[str, str]:
  """Returns the audio root (`base_path`) of each project, from the DB."""
  try:
    sources = db.get_metadata(AUDIO_SOURCES_KEY).to_dict()
  except KeyError:
    return {}
  return {
      g['dataset_name']: str(g['base_path'])
      for g in sources.get('audio_globs', ())
      if g.get('base_path')
  }


def resolve_path(
    db: interface.HopliteDBInterface,
    deployment: datatypes.Deployment | None,
    recording: datatypes.Recording,
    roots: dict[str, str] | None = None,
) -> str:
  """Returns the full audio location of `recording`.

  Args:
    db: The database.
    deployment: The recording's deployment.
    recording: The recording.
    roots: Optional result of `get_audio_roots(db)`, to avoid re-reading the
      metadata when resolving many recordings.

  Raises:
    ValueError: If the recording's project has no audio root.
  """
  project = deployment.project if deployment is not None else None
  if roots is None:
    roots = get_audio_roots(db)
  if project not in roots:
    raise ValueError(
        f'No audio root for project {project!r} (recording'
        f' {recording.filename!r}). Known projects: {sorted(roots)}. Set one'
        ' with `update_audio_root`.'
    )
  return join_root(roots[project], recording.filename)


def resolve_recording_path(
    db: interface.HopliteDBInterface, recording: datatypes.Recording
) -> str:
  """Like `resolve_path`, but looks up the recording's deployment in `db`."""
  deployment = (
      db.get_deployment(recording.deployment_id)
      if recording.deployment_id is not None
      else None
  )
  return resolve_path(db, deployment, recording)


def replace_prefix(root: str, old_prefix: str, new_prefix: str) -> str | None:
  """Replaces `old_prefix` with `new_prefix` in `root`.

  The prefix must match whole path components: '/data/a' matches '/data/a' and
  '/data/a/x' but not '/data/ab'.

  Returns:
    The new root, or None if `old_prefix` is not a prefix of `root`.
  """
  root = normalize_root(root)
  old = normalize_root(old_prefix)
  new = normalize_root(new_prefix)
  if root == old:
    return new
  sep_old = old if old.endswith('/') else old + '/'
  if root.startswith(sep_old):
    rest = root[len(sep_old) :]
    return (new if new.endswith('/') else new + '/') + rest
  return None


@dataclasses.dataclass(frozen=True)
class RootChange:
  """A planned or applied change to one project's audio root."""

  project: str
  old_root: str
  new_root: str


def _sample_exists(
    db: interface.HopliteDBInterface,
    project: str,
    new_root: str,
    num_samples: int,
) -> bool | None:
  """Checks that some of the project's recordings exist under `new_root`.

  Returns:
    True/False if at least one file was checked; None if the project has no
    recordings to check.
  """
  filenames = []
  for d in db.get_all_deployments(config_dict.create(eq=dict(project=project))):
    filenames.extend(
        r.filename
        for r in db.get_all_recordings(
            filter=config_dict.create(eq=dict(deployment_id=d.id))
        )
    )
  if not filenames:
    return None
  # Spread the samples over the recordings, rather than taking the first few.
  step = max(1, len(filenames) // num_samples)
  sample = filenames[::step][:num_samples]
  return all(epath.Path(join_root(new_root, f)).exists() for f in sample)


def update_audio_root(
    db: interface.HopliteDBInterface,
    old_prefix: str,
    new_prefix: str,
    project: str | None = None,
    dry_run: bool = False,
    validate: bool = True,
    num_validation_samples: int = 5,
) -> Sequence[RootChange]:
  """Replaces a prefix of the audio roots of (a subset of) the projects.

  For example, if an entire audio folder moved from `/media/old` to `/mnt/new`,
  or was copied to a bucket:

    update_audio_root(db, '/media/old', 'gs://my-bucket/audio')

  Projects whose root does not start with `old_prefix` are left alone.

  Args:
    db: The database.
    old_prefix: The prefix to replace (matched on whole path components).
    new_prefix: The replacement prefix. Local path or URI.
    project: If set, only update this project.
    dry_run: If True, return the planned changes without applying them.
    validate: If True, check that a sample of each affected project's
      recordings exist under the new root, and raise (changing nothing) if not.
      For remote roots this costs a few requests per project and needs
      credentials; pass False to skip.
    num_validation_samples: Number of recordings to check per project.

  Returns:
    The changes made (or planned, for a dry run).

  Raises:
    FileNotFoundError: If validation fails for any project.
    ValueError: If no project matched.
  """
  try:
    sources = db.get_metadata(AUDIO_SOURCES_KEY).to_dict()
  except KeyError:
    raise ValueError('The database has no audio_sources metadata.') from None

  changes = []
  for glob in sources.get('audio_globs', ()):
    name = glob.get('dataset_name')
    if (project is not None and name != project) or not glob.get('base_path'):
      continue
    new_root = replace_prefix(glob['base_path'], old_prefix, new_prefix)
    if new_root is not None:
      changes.append(RootChange(name, str(glob['base_path']), new_root))
  if not changes:
    raise ValueError(
        f'No project has an audio root starting with {old_prefix!r}.'
    )

  if validate:
    failed = [
        c.project
        for c in changes
        if _sample_exists(db, c.project, c.new_root, num_validation_samples)
        is False
    ]
    if failed:
      raise FileNotFoundError(
          'Recordings not found under the new audio root for projects: '
          + ', '.join(failed)
          + '. Nothing was changed. Pass validate=False to skip this check.'
      )

  if dry_run:
    return changes

  new_roots = {c.project: c.new_root for c in changes}
  for glob in sources['audio_globs']:
    if glob.get('dataset_name') in new_roots:
      glob['base_path'] = new_roots[glob['dataset_name']]
  db.insert_metadata(AUDIO_SOURCES_KEY, config_dict.ConfigDict(sources))
  db.commit()
  return changes
