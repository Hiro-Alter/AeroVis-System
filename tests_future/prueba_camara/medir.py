import sys, time, json, csv, hashlib, zlib, os
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime
import cv2, numpy as np, mediapipe as mp, torch
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
from src.runtime import recognition_worker as rw
from src.vision.hand_landmarks import HandLandmarkDetector
from PySide6.QtCore import QCoreApplication
app=QCoreApplication([])
out=Path(__file__).resolve().parent/datetime.now().strftime('%Y%m%d_%H%M%S')
out.mkdir()
config=json.loads((root/'config/app_config.json').read_text('utf8'))
config['logs']={'directory':str(out)}
clock=time.perf_counter
def elapsed(t):return 1000*(clock()-t)
meta={'opencv':cv2.__version__,'mp':mp.__version__,'torch':torch.__version__,'python':sys.version,'config':config,'sha256':{k:hashlib.sha256((root/k).read_bytes()).hexdigest() for k in ['src/runtime/recognition_worker.py','src/vision/hand_landmarks.py','src/vision/camera.py','config/app_config.json']}}
print(out,flush=True)
rows=[]
def save():
 with (out/'ciclos.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
  w.writeheader()
  w.writerows(rows)
 (out/'entorno.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
 summary=[]
 for mode in dict.fromkeys(r['modo'] for r in rows):
  g=[r for r in rows if r['modo']==mode]
  vals=lambda key:np.array([r[key] for r in g if key in r])
  s=dict(modo=mode,n=len(g),roi=sum(vals('roi')).item() if len(vals('roi')) else None,hz=1000/vals('total').mean())
  for key in ['total','lectura','mp','vision','clasificar','pausa','sin_lectura','pipeline']:
   x=vals(key)
   if len(x):s[key]=[round(float(v),4) for v in [x.mean(),*np.percentile(x,[50,95])]]
  summary.append(s)
 (out/'medidas.json').write_text(json.dumps(summary,indent=2))
 print(summary[-1],flush=True)
def alone(label):
 cap=cv2.VideoCapture(0,cv2.CAP_DSHOW)
 try:
  assert cap.isOpened()
  prev=None
  for i in range(-20,100):
   t=clock()
   ok,img=cap.read()
   ms=elapsed(t)
   assert ok
   crc=zlib.crc32(img)
   if i>=0:rows.append(dict(modo=label,i=i,total=(t-last)*1000,lectura=ms,igual=int(crc==prev)))
   last=t
   prev=crc
  meta[label]=[img.shape,cap.getBackendName(),int(cap.get(cv2.CAP_PROP_FOURCC))]
 finally:cap.release()
 save()
original_cam=rw.CameraDevice
original_detect=HandLandmarkDetector.__init__
original_pipeline=rw.VisionPipeline.process
original_predict=rw.GesturePredictor.predict_roi
class Camera(original_cam):
 def open(self):
  if live:super().open()
 def read(self):
  global start,row,current
  start=clock()
  row={'modo':label,'i':i,'roi':0}
  if live:
   ok,current=self._capture.read()
   assert ok
   if i>=-warm and gate:frames.append(current)
  else:current=frames[i+warm]
  row['lectura']=elapsed(start)
  return cv2.flip(current,1) if self.mirror else current
 def release(self):
  if live:super().release()
def detector(self,*a,**kw):
 original_detect(self,*a,**kw)
 inner=self._hands.process
 def timer(img):
  t=clock()
  value=inner(img)
  row['mp']=elapsed(t)
  return value
 self._hands.process=timer
def vision(self,img):
 t=clock()
 result=original_pipeline(self,img)
 row['vision']=elapsed(t)
 return result
def predict(self,img):
 row['roi']=1
 t=clock()
 result=original_predict(self,img)
 row['clasificar']=elapsed(t)
 return result
rw.CameraDevice=Camera
HandLandmarkDetector.__init__=detector
rw.VisionPipeline.process=vision
rw.GesturePredictor.predict_roi=predict
class Logger(rw.CsvSessionLogger):
 def log(self,event_type,**kw):
  if event_type=='system_error':print(kw,flush=True)
  if event_type=='model_loaded':meta['device']=kw['airsim_status']
  if 'pipeline_time_ms' in kw:row['pipeline']=float(kw['pipeline_time_ms'])
  super().log(event_type,**{k:v for k,v in kw.items() if k not in ['gesture','command','confidence']})
rw.CsvSessionLogger=Logger
stub=SimpleNamespace(connected=False,status=SimpleNamespace(message='offline',connected=False,accepted=False))
warm=15
length=75
pauses=[10,0,0,10]
def sleep(_):
 global i,block,gate,streak,label
 pause=pauses[block] if live else 0
 t=clock()
 time.sleep(pause/1000)
 row['pausa']=elapsed(t)
 row['total']=elapsed(start)
 row['sin_lectura']=row['total']-row['lectura']-row['pausa']
 if not gate:
  streak=streak+1 if row['roi'] else 0
  if streak>=8 or clock()-waiting>25:
   gate=True
   print('Inicio de bloques',streak,flush=True)
  return
 if i>=0:rows.append(row)
 i+=1
 if i==length:
  block+=1
  if block==len(pauses):worker._stop_requested=True
  else:
   i=-warm
   label=f'vivo_{block+1}_{pauses[block]}'
rw.time=SimpleNamespace(perf_counter=clock,sleep=sleep)
def run():
 global worker
 worker=rw.RecognitionWorker(config,0,'resnet18',stub)
 worker.status_ready.connect(lambda s:print(s,flush=True))
 worker.run()
 assert worker._stop_requested
 save()
alone('camara_A')
live=True
gate=False
streak=block=0
i=-warm
label='vivo_1_10'
frames=[]
waiting=clock()
run()
print('Fin de captura con mano',flush=True)
assert len(frames)==len(pauses)*(warm+length)
alone('camara_B')
live=False
pauses=[0]*4
for b in range(4):
 i=-warm
 block=0
 pauses=[0]
 label=f'ram_{b+1}'
 if b:frames=frames[warm+length:]
 run()
