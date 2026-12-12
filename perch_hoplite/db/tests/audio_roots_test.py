# coding=utf-8
# Copyright 2026 The Perch Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for audio_roots."""

import os
import tempfile

from ml_collections import config_dict
from perch_hoplite.db import audio_roots
from perch_hoplite.db import in_mem_impl
from perch_hoplite.db import parquet_scores_impl
from perch_hoplite.db import sqlite_usearch_impl

from absl.testing import absltest
from absl.testing import parameterized


class ReplacePrefixTest(parameterized.TestCase):

  @parameterized.parameters(
      ('/a/b', '/a', '/x', '/x/b'),
      ('/a', '/a', '/x', '/x'),
      ('/a/b/', '/a/', 'gs://bkt/y', 'gs://bkt/y/b'),
      ('gs://bkt/y/b', 'gs://bkt/y', '/local', '/local/b'),
      ('s3://b/a', 's3://b', 'gs://c', 'gs://c/a'),
      ('/ab', '/a', '/x', None),  # Whole components only.
      ('/c/b', '/a', '/x', None),
  )
  def test_replace_prefix(self, root, old, new, expected):
    self.assertEqual(audio_roots.replace_prefix(root, old, new), expected)

  @parameterized.parameters(
      ('/a/b', 'f.wav', '/a/b/f.wav'),
      ('gs://bkt/a/', 'd/f.wav', 'gs://bkt/a/d/f.wav'),
      ('/', 'f.wav', '/f.wav'),
  )
  def test_join_root(self, root, filename, expected):
    self.assertEqual(audio_roots.join_root(root, filename), expected)

  @parameterized.parameters('/abs/f.wav', 'gs://b/f.wav', 'a\\f.wav', 'C:/f')
  def test_validate_filename_rejects(self, filename):
    with self.assertRaises(ValueError):
      audio_roots.validate_filename(filename)


DB_TYPES = ('in_mem', 'sqlite_usearch', 'parquet')


class UpdateAudioRootTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.tempdir = tempfile.mkdtemp()

  def get_db(self, db_type):
    if db_type == 'in_mem':
      return in_mem_impl.InMemoryGraphSearchDB.create(embedding_dim=8)
    if db_type == 'parquet':
      return parquet_scores_impl.ParquetScoresDB.create(
          db_path=os.path.join(self.tempdir, 'pdb'), class_labels=('a', 'b')
      )
    return sqlite_usearch_impl.SQLiteUSearchDB.create(
        db_path=os.path.join(self.tempdir, 'db'),
        usearch_cfg=sqlite_usearch_impl.get_default_usearch_config(8),
    )

  def _populate(self, db):
    db.insert_metadata(
        'audio_sources',
        config_dict.ConfigDict({
            'audio_globs': [
                {'dataset_name': 'p', 'base_path': '/old/audio'},
                {'dataset_name': 'other', 'base_path': '/old/audio/z'},
                {'dataset_name': 'far', 'base_path': '/elsewhere/q'},
            ]
        }),
    )
    for project in ('p', 'other', 'far'):
      dep = db.insert_deployment(name='d1', project=project)
      db.insert_recording('d1/x.wav', deployment_id=dep)

  def _roots(self, db):
    return audio_roots.get_audio_roots(db)

  @parameterized.parameters(*DB_TYPES)
  def test_resolve(self, db_type):
    db = self.get_db(db_type)
    self._populate(db)
    for rec in db.get_all_recordings():
      path = audio_roots.resolve_recording_path(db, rec)
      self.assertTrue(path.endswith('/d1/x.wav'))
    dep = db.insert_deployment(name='d', project='unknown')
    rec = db.get_recording(db.insert_recording('d/y.wav', deployment_id=dep))
    with self.assertRaises(ValueError):
      audio_roots.resolve_recording_path(db, rec)

  @parameterized.parameters(*DB_TYPES)
  def test_update_all(self, db_type):
    db = self.get_db(db_type)
    self._populate(db)
    changes = audio_roots.update_audio_root(
        db, '/old/audio', 'gs://bkt/audio', validate=False
    )
    self.assertLen(changes, 2)
    self.assertEqual(
        self._roots(db),
        {
            'p': 'gs://bkt/audio',
            'other': 'gs://bkt/audio/z',
            'far': '/elsewhere/q',
        },
    )
    rec = db.get_all_recordings()[0]
    self.assertTrue(
        audio_roots.resolve_recording_path(db, rec).startswith('gs://bkt/audio')
    )

  @parameterized.parameters(*DB_TYPES)
  def test_update_filtered_and_dry_run(self, db_type):
    db = self.get_db(db_type)
    self._populate(db)
    audio_roots.update_audio_root(
        db, '/old/audio', '/new', project='other', validate=False, dry_run=True
    )
    self.assertEqual(self._roots(db)['other'], '/old/audio/z')
    audio_roots.update_audio_root(
        db, '/old/audio', '/new', project='other', validate=False
    )
    self.assertEqual(self._roots(db)['other'], '/new/z')
    self.assertEqual(self._roots(db)['p'], '/old/audio')

  @parameterized.parameters(*DB_TYPES)
  def test_validation_failure_changes_nothing(self, db_type):
    db = self.get_db(db_type)
    self._populate(db)
    with self.assertRaises(FileNotFoundError):
      audio_roots.update_audio_root(db, '/old/audio', '/does/not/exist')
    self.assertEqual(self._roots(db)['p'], '/old/audio')

  @parameterized.parameters(*DB_TYPES)
  def test_validation_passes_when_files_exist(self, db_type):
    db = self.get_db(db_type)
    new_root = os.path.join(self.tempdir, 'new')
    os.makedirs(os.path.join(new_root, 'd1'))
    open(os.path.join(new_root, 'd1', 'x.wav'), 'w').close()
    self._populate(db)
    audio_roots.update_audio_root(db, '/old/audio', new_root, project='p')
    self.assertEqual(self._roots(db)['p'], new_root)

  @parameterized.parameters(*DB_TYPES)
  def test_no_match_raises(self, db_type):
    db = self.get_db(db_type)
    self._populate(db)
    with self.assertRaises(ValueError):
      audio_roots.update_audio_root(db, '/nope', '/x', validate=False)

  @parameterized.parameters(*DB_TYPES)
  def test_no_metadata_raises(self, db_type):
    db = self.get_db(db_type)
    with self.assertRaises(ValueError):
      audio_roots.update_audio_root(db, '/a', '/b', validate=False)


if __name__ == '__main__':
  absltest.main()
