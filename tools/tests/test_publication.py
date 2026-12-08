import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('scan',Path(__file__).resolve().parents[1]/'check_publication.py')
scan=importlib.util.module_from_spec(spec)
spec.loader.exec_module(scan)

class PublicationTests(unittest.TestCase):
    def test_example_cannot_publish_credential_assignment(self):
        self.assertIn('nonempty example setting',scan.issues(Path('.env.example'),'HEYGEN_API_KEY=private-value'))
        self.assertEqual(scan.issues(Path('.env.example'),'# local only\nHEYGEN_API_KEY=\n'),[])
    def test_runtime_files_are_rejected_even_when_tracked(self):
        self.assertTrue(scan.issues(Path('video-factory-app/data/channels/private.json'),'{}'))
        self.assertTrue(scan.issues(Path('voiceover-factory/.env'),'KEY=value'))
        self.assertTrue(scan.issues(Path('weights/model.safetensors')))
    def test_high_confidence_token_and_signed_url_are_rejected(self):
        token='gh'+'p_'+'x'*36
        self.assertIn('provider credential',scan.issues(Path('settings.py'),token))
        url='https://example.invalid/a?Signature='+'x'*50
        self.assertIn('signed download URL',scan.issues(Path('download.json'),url))
    def test_fixture_and_documentation_are_allowed(self):
        self.assertEqual(scan.issues(Path('tests/example.py'),'SECRET = "hg_test_SECRET_KEY_1234567890"'),[])
        self.assertEqual(scan.issues(Path('docs/assets/demo-preview.jpg')),[])
if __name__=='__main__':unittest.main()
