# -*- coding: utf-8 -*-
# Copyright (c) 2026, IgGM. All rights reserved.
import io
import json
import os
import tempfile
import urllib.parse as urlparse

import requests


def get_tmp_dpath():
    """Return a freshly created temporary directory path.

    Honours the TMPDIR_PRFX env var; falls back to ./tmp.
    """
    tmp_dpath_prfx = os.environ.get('TMPDIR_PRFX', os.path.join(os.getcwd(), 'tmp'))
    os.makedirs(tmp_dpath_prfx, exist_ok=True)
    tmp_dpath = tempfile.TemporaryDirectory(dir=tmp_dpath_prfx).name  # pylint: disable=consider-using-with
    os.makedirs(tmp_dpath, exist_ok=True)
    return tmp_dpath


def filename_from_url(url):
    """Extract a filename from a URL, or return None if not derivable."""
    fname = os.path.basename(urlparse.urlparse(url).path)
    if len(fname.strip(" \n\t.")) == 0:
        return None
    return fname


def download_file(url, output=None, overwrite=False, max_try_times=10):
    """Download `url` to `output`, retrying up to `max_try_times` times."""
    if output is None:
        output = filename_from_url(url) or 'download.IgGM'

    if os.path.isfile(output) and not overwrite:
        print(f'file already exists: {output}')
        return output

    for _ in range(max_try_times):
        response = requests.get(url)
        if response.status_code != 200:
            continue
        with open(output, mode='wb') as f:
            f.write(response.content)
        return output

    print(f'failed to download {url}')
    return None


def jload(f, mode='r', object_pairs_hook=None):
    """Load a JSON file (path or file-like) into a Python object."""
    if not isinstance(f, io.IOBase):
        f = open(f, mode=mode)
    try:
        return json.load(f, object_pairs_hook=object_pairs_hook)
    finally:
        f.close()


def jdump(obj, f, mode='w', indent=4, default=str):
    """Dump `obj` (dict / list / str) to a JSON file.

    Args:
        obj: object to be written.
        f: file handle or string path.
        mode: file open mode.
        indent: JSON indent.
        default: fallback serializer for non-serialisable entries.
    """
    is_fio = isinstance(f, io.IOBase)
    if not is_fio:
        folder = os.path.dirname(f)
        if folder:
            os.makedirs(folder, exist_ok=True)
        f = open(f, mode=mode)

    if isinstance(obj, (dict, list)):
        json.dump(obj, f, indent=indent, default=default)
    elif isinstance(obj, str):
        f.write(obj)
    else:
        raise ValueError(f'Unexpected type: {type(obj)}')

    if not is_fio:
        f.close()
