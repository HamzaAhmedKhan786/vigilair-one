"""Download a bounded, attributed ESC-50 household-sound subset for this course demo."""
from pathlib import Path
import csv,hashlib,io,json,time,urllib.request,wave
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
BASE='https://raw.githubusercontent.com/karolpiczak/ESC-50/master/'
CATEGORIES={'vacuum_cleaner','washing_machine','clock_tick','keyboard_typing','breathing','snoring','coughing','laughing'}

def main():
    out=ROOT/'data/esc50-room';audio=out/'audio';audio.mkdir(parents=True,exist_ok=True)
    text=urllib.request.urlopen(BASE+'meta/esc50.csv',timeout=30).read()
    (out/'esc50.csv').write_bytes(text);(out/'LICENSE').write_bytes(urllib.request.urlopen(BASE+'LICENSE',timeout=30).read())
    rows=[r for r in csv.DictReader(io.StringIO(text.decode())) if r['category'] in CATEGORIES]
    def fetch(row):
        name=row['filename'];assert Path(name).name==name and name.endswith('.wav')
        path=audio/name
        if not path.exists():
            for attempt in range(3):
                try:
                    data=urllib.request.urlopen(BASE+'audio/'+name,timeout=30).read(1_000_001)
                    if len(data)>1_000_000:raise ValueError('Unexpected ESC clip size')
                    with wave.open(io.BytesIO(data),'rb') as w:assert w.getnframes()/w.getframerate()==5
                    temporary=path.with_suffix('.part');temporary.write_bytes(data);temporary.replace(path);break
                except Exception:
                    if attempt==2:raise
                    time.sleep(1)
        return dict(row,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),usage='background_test' if row['fold']=='5' else 'training_negative')
    with ThreadPoolExecutor(max_workers=4) as pool:
        records=[]
        for i,row in enumerate(pool.map(fetch,rows)):
            records.append(row)
            if i%40==0:print('ESC-50 downloaded',i,'/',len(rows),flush=True)
    manifest={'source':'https://github.com/karolpiczak/ESC-50','license':'CC BY-NC 3.0, with per-clip attribution in LICENSE',
      'categories':sorted(CATEGORIES),'records':records,'training_folds':[1,2,3,4],'heldout_background_fold':5,
      'note':'These non-drone dominant categories are used as background negatives. The held-out fold is not used to choose thresholds; it contains no positive drone examples.'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('ESC subset ready',len(records),'clips',flush=True)
if __name__=='__main__':main()
