"""Native filesystem regression tests; fixture content never enters an eval task."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest

from are.simulation.apps.sandbox_file_system import SandboxLocalFileSystem
from are.simulation.apps.utils.fallback_file_system import FallbackFileSystem
from are.simulation.exceptions import FatalError

from experiments.concord_gaia_audit_20261029.asset_guard import MissingResourceError, strict_asset_guard


class AssetGuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.backing = self.root / 'public'
        self.backing.mkdir()
        self.records = []
        for name, body in [('known.txt', b'official fixture'), ('empty.mp3', b'')]:
            (self.backing / name).write_bytes(body)
            self.records.append({'rfilename': 'demo_filesystem/' + name,
                'sha256': hashlib.sha256(body).hexdigest(), 'size': len(body), 'verified': True})
        self.manifest = {'filesystem_root': str(self.backing), 'verified_files': self.records}
        self.failures = []
        self.empties = []
        self.instances = []

    def tearDown(self):
        self.instances.clear()
        self.temp.cleanup()

    def fs(self):
        fs = SandboxLocalFileSystem(sandbox_dir=str(self.root), state_directory=str(self.backing))
        self.instances.append(fs)
        fs.load_state({'files': {'name': '/', 'type': 'directory', 'children': [
            {'name': name, 'type': 'file'} for name in ['known.txt', 'missing.txt', 'empty.mp3']]}})
        return fs

    def guard(self):
        return strict_asset_guard(self.manifest, self.failures.append, self.empties.append)

    def test_missing_reads_raise_fatal_and_report(self):
        with self.guard():
            fs = self.fs()
            path = str(Path(fs.tmpdir) / 'missing.txt')
            operations = [lambda: fs.open('/missing.txt', 'rb'), lambda: fs.cat('/missing.txt'),
                lambda: fs.local_fs.head(path), lambda: fs.local_fs.copy(path, path + '.copy'),
                lambda: fs.local_fs.mv(path, path + '.moved')]
            for operation in operations:
                with self.assertRaises(MissingResourceError) as error:
                    operation()
                self.assertIsInstance(error.exception, FatalError)
            self.assertEqual(len(self.failures), len(operations))
            self.assertTrue(fs.exists('/missing.txt'))

    def test_published_bytes_and_legitimate_empty_are_preserved(self):
        with self.guard() as audit:
            fs = self.fs()
            self.assertEqual(fs.cat('/known.txt'), b'official fixture')
            self.assertEqual(fs.cat('/empty.mp3'), b'')
            self.assertEqual(fs.cat('/empty.mp3'), b'')
            self.assertEqual(len(self.empties), 1)
            self.assertFalse(self.empties[0]['missing'])
            self.assertEqual(audit.events, self.empties)
            self.assertFalse(self.failures)

    def test_explicit_overwrites_include_empty_files(self):
        with self.guard():
            fs = self.fs()
            with fs.open('/missing.txt', 'wb') as stream:
                stream.write(b'new world state')
            self.assertEqual(fs.cat('/missing.txt'), b'new world state')
            with fs.open('/missing.txt', 'wb'):
                pass
            self.assertEqual(fs.cat('/missing.txt'), b'')
            self.assertFalse(self.failures)

    def test_external_write_is_real_world_state(self):
        with self.guard():
            fs = self.fs()
            (Path(fs.tmpdir) / 'missing.txt').write_bytes(b'world update')
            self.assertEqual(fs.cat('/missing.txt'), b'world update')

    def test_append_cannot_assume_missing_old_body_is_empty(self):
        with self.guard():
            fs = self.fs()
            with self.assertRaises(MissingResourceError):
                fs.open('/missing.txt', 'ab')

    def test_timestamp_change_does_not_turn_placeholder_into_known_body(self):
        with self.guard():
            fs = self.fs()
            os.utime(Path(fs.tmpdir) / 'missing.txt', (1, 1))
            with self.assertRaises(MissingResourceError):
                fs.cat('/missing.txt')

    def test_recursive_and_glob_cat_do_not_bypass_guard(self):
        with self.guard():
            fs = self.fs()
            with self.assertRaises(MissingResourceError):
                fs.local_fs.cat(fs.tmpdir, recursive=True)
            with self.assertRaises(MissingResourceError):
                fs.local_fs.cat(str(Path(fs.tmpdir) / '*.txt'))

    def test_existing_body_without_verification_is_blocked(self):
        self.records[0]['verified'] = False
        with self.guard():
            fs = self.fs()
            with self.assertRaises(MissingResourceError):
                fs.cat('/known.txt')

    def test_deleted_file_is_not_restored(self):
        with self.guard():
            fs = self.fs()
            fs.rm('/known.txt')
            with self.assertRaises(FileNotFoundError):
                fs.cat('/known.txt')
            self.assertFalse(fs.exists('/known.txt'))
            fs.rm('/missing.txt')
            with self.assertRaises(FileNotFoundError):
                fs.open('/missing.txt', 'rb')
            self.assertFalse(self.failures)

    def test_verified_manifest_is_not_trusted_after_backing_tamper(self):
        with self.guard():
            fs = self.fs()
            (self.backing / 'known.txt').write_bytes(b'wrong')
            with self.assertRaises(MissingResourceError):
                fs.cat('/known.txt')

    def test_load_state_reset_does_not_keep_previous_write_exemption(self):
        with self.guard():
            fs = self.fs()
            with fs.open('/missing.txt', 'wb') as stream:
                stream.write(b'previous world')
            fs.load_state({'files': {'name': '/', 'type': 'directory', 'children': [
                {'name': 'missing.txt', 'type': 'file'}]}})
            with self.assertRaises(MissingResourceError):
                fs.cat('/missing.txt')

    def test_patches_restore_after_failure(self):
        original = FallbackFileSystem._ensure_file_loaded
        with self.assertRaises(MissingResourceError):
            with self.guard():
                self.fs().cat('/missing.txt')
        self.assertIs(FallbackFileSystem._ensure_file_loaded, original)


if __name__ == '__main__':
    unittest.main()
