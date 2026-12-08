import base64
import io
import json
import unittest
import urllib.error
from unittest.mock import patch

from PIL import Image
from pydantic import ValidationError

from director import DirectorRequest, PromptDirector


def frame():
    image = Image.new('RGB', (1024, 1024), 'red')
    image.paste('blue', (512, 0, 1024, 1024))
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


def response(body):
    stream = io.BytesIO(json.dumps(body).encode())
    return stream


class DirectorTests(unittest.TestCase):
    def request(self, **overrides):
        values = dict(image=frame(), center=(0.25, 0.5),
                      step=7)
        values.update(overrides)
        return DirectorRequest(**values)

    def mock_ollama(self, send, prompts=None):
        bodies = iter(prompts or ['Fine amber grains glint across a crimson surface in warm light.'])
        calls = []
        def reply(req, **kwargs):
            if req.full_url.endswith('/api/show'):
                return response({'capabilities': ['completion', 'vision']})
            calls.append(json.loads(req.data))
            return response({'done': True, 'done_reason': 'stop',
                             'message': {'content': next(bodies)}})
        send.side_effect = reply
        return calls

    @patch('director.urllib.request.urlopen')
    def test_local_plain_prompt_uses_current_crop(self, send):
        calls = self.mock_ollama(send)
        request = self.request()
        out = PromptDirector().next(request)
        payload = calls[0]
        context = json.loads(payload['messages'][1]['content'])
        self.assertEqual(set(context), {'variation'})
        self.assertEqual(context['variation'], 'medium')
        self.assertFalse(payload['think'])
        self.assertFalse(payload['stream'])
        self.assertNotIn('format', payload)
        self.assertEqual(payload['options']['num_predict'], 96)
        crop = Image.open(io.BytesIO(base64.b64decode(payload['messages'][1]['images'][0])))
        self.assertEqual(crop.size, (256, 256))
        self.assertEqual(crop.getpixel((128, 128)), (255, 0, 0))
        self.assertEqual(out['prompt'], 'Fine amber grains glint across a crimson surface in warm light.')
        self.assertEqual(set(out), {'prompt', 'model', 'step', 'seed', 'seconds'})

    @patch('director.urllib.request.urlopen')
    def test_changing_click_changes_pixels_given_to_model(self, send):
        calls = self.mock_ollama(send, ['Fine surface texture.'] * 2)
        director = PromptDirector()
        director.next(self.request(center=(0.25, 0.5), zoom_factor=2))
        director.next(self.request(center=(0.75, 0.5), zoom_factor=4))
        crops = [Image.open(io.BytesIO(base64.b64decode(c['messages'][1]['images'][0]))) for c in calls]
        self.assertEqual(crops[0].getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(crops[1].size, (256, 256))
        self.assertEqual(crops[1].getpixel((0, 0)), (0, 0, 255))
        # Verify the generator receives the same source pixels before upscaling.
        import app
        import numpy as np
        for center, factor, crop in zip([(0.25, 0.5), (0.75, 0.5)], [2, 4], crops):
            with patch.object(app.generator, 'generate', return_value=(crop, {})) as generate:
                output = app.zoom(app.Request(image=frame(), center=center, zoom_factor=factor, backend='diffusion', prompt='test'))
                for key in ('image', 'raw', 'baseline'):
                    view = Image.open(io.BytesIO(base64.b64decode(output[key].split(',')[1])))
                    self.assertEqual(view.size, (1024, 1024))
                np.testing.assert_array_equal(np.asarray(generate.call_args.args[0]), np.asarray(crop))

    @patch('director.urllib.request.urlopen')
    def test_escape_director_reads_the_destination_crop(self, send):
        calls = self.mock_ollama(send, ['A wide canyon with red cliffs and a blue river.'])
        output = PromptDirector().next(self.request(center=(0, 0), mode='escape'))
        payload = calls[0]
        image = Image.open(io.BytesIO(base64.b64decode(payload['messages'][1]['images'][0])))
        self.assertEqual(image.size, (256, 256))
        self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(image.getpixel((255, 0)), (255, 0, 0))
        self.assertIn('expansive world', payload['messages'][0]['content'])
        self.assertEqual(output['prompt'], 'A wide canyon with red cliffs and a blue river.')

    @patch('director.urllib.request.urlopen')
    def test_first_zoom_ignores_legacy_starting_direction_and_history(self, send):
        prior = {'detail': 'Finer grain along the edge.', 'prompt': 'A red edge with finer grain.'}
        calls = self.mock_ollama(send, [prior['prompt']])
        out = PromptDirector().next(self.request(history=[prior], initial_prompt='An ancient moss forest'))
        self.assertEqual(out['prompt'], prior['prompt'])
        self.assertEqual(len(calls), 1)
        context = json.loads(calls[0]['messages'][1]['content'])
        self.assertEqual(set(context), {'variation'})
        self.assertNotIn(prior['detail'], json.dumps(calls[0]))

    @patch('director.urllib.request.urlopen')
    def test_previous_prompt_is_sent_as_context(self, send):
        prior = 'A painted train with a narrow brass window frame.'
        calls = self.mock_ollama(send)
        PromptDirector().next(self.request(previous_prompt=prior))
        messages = calls[0]['messages']
        self.assertIn('25–30 words', messages[0]['content'])
        system = ' '.join(messages[0]['content'].split())
        self.assertIn('Use the previous prompt as context', system)
        self.assertNotIn('starting direction', system)
        self.assertEqual(json.loads(messages[1]['content']),
                         {'variation': 'medium', 'previous_prompt': prior})

    @patch('director.urllib.request.urlopen')
    def test_text_only_model_is_rejected_instead_of_ignoring_image(self, send):
        send.return_value = response({'capabilities': ['completion']})
        with self.assertRaisesRegex(RuntimeError, 'cannot read images'):
            PromptDirector().next(self.request())

    @patch('director.urllib.request.urlopen')
    def test_invalid_image_is_rejected_before_model_call(self, send):
        with self.assertRaisesRegex(ValueError, 'Invalid input image'):
            PromptDirector().next(self.request(image='bad image'))
        send.assert_not_called()

    def test_invalid_coordinates_are_rejected(self):
        for center in [(-0.1, 0.5), (1.1, 0.5), (float('nan'), 0.5), (0.5, float('inf'))]:
            with self.subTest(center=center), self.assertRaises(ValidationError):
                self.request(center=center)

    @patch('director.urllib.request.urlopen', side_effect=urllib.error.URLError('refused'))
    def test_connection_failure_is_actionable(self, _):
        with self.assertRaisesRegex(RuntimeError, 'ollama serve'):
            PromptDirector().next(self.request())

    @patch('director.urllib.request.urlopen')
    def test_missing_model_is_actionable(self, send):
        send.side_effect = urllib.error.HTTPError('local', 404, 'not found', {}, io.BytesIO())
        with self.assertRaisesRegex(RuntimeError, 'ollama pull'):
            PromptDirector().next(self.request())

    @patch('director.urllib.request.urlopen')
    def test_rejects_incomplete_or_invalid_prompts(self, send):
        for body in [
            {'done': True, 'done_reason': 'length', 'message': {'content': '{}'}},
            {'done': True, 'message': {'content': '{"prompt": "only a prompt"}'}},
            {'done': True, 'message': {'content': '  '}},
        ]:
            with self.subTest(body=body):
                send.side_effect = lambda req, **kw: response({'capabilities': ['vision']} if req.full_url.endswith('/api/show') else body)
                with self.assertRaisesRegex(RuntimeError, 'incomplete image description|plain image description'):
                    PromptDirector().next(self.request())


if __name__ == '__main__':
    unittest.main()
