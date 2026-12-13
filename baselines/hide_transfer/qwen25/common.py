from pathlib import Path
import datetime,hashlib,importlib.util,json,os,shutil,sys,time
ROOT=Path(os.environ['RTP_NATIVE_WORKDIR'])
W=ROOT.parent
REL=Path(__file__).resolve().parents[3]
CONFIG=json.loads((ROOT/'settings.json').read_text())
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(data):return hashlib.sha256(data).hexdigest()
def read(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()] if Path(p).exists() else []
def load(p):return json.loads(Path(p).read_text())
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def append(p,x):
    with Path(p).open('a') as f:f.write(json.dumps(x,ensure_ascii=False)+'\n');f.flush()
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def guard():
    assert shutil.disk_usage(ROOT).free>1024**3,'Free disk below1GiB; stopping without deleting source/results'
def render_signature(image):
    """Match the native HiDe payload, which stores mode and size separately."""
    return dict(mode=image.mode, size=list(image.size), sha256=digest(image.tobytes()))


def manifest():
    rows=load(ROOT/'manifest.json')['rows']
    for row in rows:assert sha(row['image'])==row['image_sha256'],row['id']
    return rows

def progress(stage,**kw):dump(ROOT/(stage+'_progress.json'),dict(stage=stage,pid=os.getpid(),time_utc=now(),**kw))
sys.dont_write_bytecode=True
