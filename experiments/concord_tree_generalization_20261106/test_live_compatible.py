"""Run the complete keyed-wire contracts against the compatible protocol."""
import unittest
from unittest.mock import patch

from . import live_compatible, test_live_fixed


class CompatibleProtocolTests(test_live_fixed.PublicKeyedProtocolTests):
    def setUp(self):
        replacement = patch.object(test_live_fixed, 'live', live_compatible)
        replacement.start()
        self.addCleanup(replacement.stop)

    def test_remote_schema_uses_supported_array_keywords(self):
        # Provider documentation explicitly lists these keywords as HTTP 400.
        forbidden = {'uniqueItems', 'contains', 'minContains', 'maxContains', 'additionalItems'}
        def walk(value):
            if isinstance(value, dict):
                self.assertFalse(forbidden & set(value))
                for child in value.values():
                    walk(child)
            elif isinstance(value, list):
                for child in value:
                    walk(child)
        walk(live_compatible.schema_for(test_live_fixed.public()))


if __name__ == '__main__':
    unittest.main()
