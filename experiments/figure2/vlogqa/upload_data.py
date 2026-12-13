"""Upload immutable, private VlogQA data once, then wait until Kaggle can attach it."""
import argparse
import json
import time
from pathlib import Path
from requests import Session
from requests.exceptions import HTTPError, ConnectionError, Timeout, RequestException
from unittest.mock import patch
from kaggle.api.kaggle_api_extended import KaggleApi

p = argparse.ArgumentParser()
p.add_argument('--job', required=True)
a = p.parse_args()
config = json.loads((Path(a.job)/'upload_config.json').read_text(encoding='utf-8'))
api = KaggleApi()
api.authenticate()
ref = config['dataset_ref']
owner, slug = ref.split('/', 1)


def read_kaggle(operation, *args, **kwargs):
    # Retry read-only operations. Dataset creation is not retried here.
    original_send = Session.send

    def bounded_send(session, request, **options):
        if options.get('timeout') is None:
            options['timeout'] = (15, 60)
        return original_send(session, request, **options)

    for attempt in range(1, 4):
        try:
            with patch.object(Session, 'send', bounded_send):
                return operation(*args, **kwargs)
        except (ConnectionError, Timeout) as error:
            if attempt == 3:
                raise SystemExit('Cannot connect to api.kaggle.com after 3 attempts. '
                                 'No training job was submitted. Retry the same submit command when the network works.') from None
            print(f'Kaggle connection interrupted ({type(error).__name__}); '
                  f'retrying Kaggle API read {attempt + 1}/3 in 5 seconds...', flush=True)
            time.sleep(5)


def describe_http_error(error):
    response = error.response
    if response is None:
        return type(error).__name__
    try:
        body = response.json()
    except ValueError:
        body = None
    message = body.get('message') if isinstance(body, dict) else None
    detail = ' '.join(message.split())[:250] if isinstance(message, str) else response.headers.get('Content-Type', 'unknown response type')
    return f'HTTP {response.status_code} ({detail})'


if api.get_config_value(api.CONFIG_NAME_USER) != owner:
    raise SystemExit(f'Kaggle credentials must belong to dataset owner {owner}.')

print('Checking owned Kaggle datasets:', ref, flush=True)
try:
    owned = read_kaggle(api.dataset_list, mine=True, search=slug)
except RequestException as error:
    raise SystemExit(f'Kaggle dataset listing failed: {describe_http_error(error)}') from None

exists = any(getattr(item, 'ref', None) == ref for item in (owned or []))
if not exists:
    print('Uploading private dataset:', ref, flush=True)
    try:
        response = api.dataset_create_new(config['folder'], public=False, convert_to_csv=False)
    except RequestException as error:
        raise SystemExit(f'Kaggle dataset creation failed: {describe_http_error(error)}') from None
    if getattr(response, 'error', None):
        raise SystemExit(f'Kaggle dataset creation failed: {response.error}')

deadline = time.monotonic() + 900
unavailable_checks = 0
while True:
    try:
        status = read_kaggle(api.dataset_status, ref)
        unavailable_checks = 0
    except HTTPError as error:
        # A newly created dataset may not be visible while Kaggle registers it.
        unavailable_checks += 1
        if (exists or error.response is None or error.response.status_code not in (403, 404)
                or unavailable_checks >= 4):
            raise SystemExit(f'Kaggle dataset status failed: {describe_http_error(error)}') from None
        status = 'waiting for Kaggle to register the private dataset'
    print('Dataset status:', status, flush=True)
    if status == 'ready':
        break
    if status in ('error', 'failed'):
        raise RuntimeError(f'Dataset processing failed: {ref}: {status}')
    if time.monotonic() > deadline:
        raise TimeoutError(f'Dataset not ready; retry the same submit command later: {ref}')
    time.sleep(10)
print('Dataset ready:', ref, flush=True)
