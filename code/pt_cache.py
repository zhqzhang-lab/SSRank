"""Optional local-SSD PT cache. Dataset/split identity remains the original root."""
import json
import os
from pathlib import Path
import shutil
import tempfile


def cached_pt(source,cache_dir,kind):
    source=Path(source)
    if cache_dir is None:return source
    target=Path(cache_dir)/kind/source.name
    if target.resolve()==source.resolve():return source
    target.parent.mkdir(parents=True,exist_ok=True)
    stamp=target.with_suffix(target.suffix+'.source.json')
    stat=source.stat()
    expected={'source':str(source.resolve()),'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}
    if target.exists() and stamp.exists():
        try:
            if target.stat().st_size==stat.st_size and json.loads(stamp.read_text())==expected:return target
        except (OSError,ValueError):pass
    # Atomic per-file publication. An incomplete cache entry is never consumed.
    with tempfile.NamedTemporaryFile(dir=target.parent,prefix='.'+target.name,suffix='.tmp',delete=False) as handle:
        temporary=Path(handle.name)
    meta_tmp=temporary.with_suffix('.json')
    try:
        if shutil.disk_usage(target.parent).free < stat.st_size+1024**3:
            raise OSError(f'Insufficient SSD cache space: {target.parent}; need file size plus 1 GiB reserve')
        shutil.copyfile(source,temporary)
        now=source.stat()
        if temporary.stat().st_size!=stat.st_size or now.st_size!=stat.st_size or now.st_mtime_ns!=stat.st_mtime_ns:
            raise RuntimeError(f'Source changed during cache copy: {source}')
        meta_tmp.write_text(json.dumps(expected))
        os.replace(temporary,target);os.replace(meta_tmp,stamp)
        return target
    finally:
        temporary.unlink(missing_ok=True);meta_tmp.unlink(missing_ok=True)
