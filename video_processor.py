import cv2
from ultralytics import YOLO
import datetime
from database import save_detection

# Carregar modelo YOLOv8 nano para alta velocidade
model = YOLO('yolov8n.pt')

# Criar arquivo de configuração customizado para o ByteTrack
# Isso aumenta a persistência de objetos que sofrem oclusão (ex: pessoa escondida por um carro)
custom_tracker_path = "custom_bytetrack.yaml"
with open(custom_tracker_path, "w") as f:
    f.write("""
tracker_type: bytetrack
track_high_thresh: 0.3    # Limiar menor para detectar objetos pficialmente ocultos
track_low_thresh: 0.1
new_track_thresh: 0.4
track_buffer: 120         # Memória de 120 frames (permite sumir por 4s a 30fps sem perder o ID)
match_thresh: 0.95        # Alta tolerância na variação de tamanho do objeto ao reaparecer
fuse_score: True          # Parâmetro obrigatório do motor do Ultralytics
""")

def process_video_generator(video_path, video_name, start_time: datetime.datetime, end_time: datetime.datetime):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise Exception("Erro ao abrir vídeo.")
        
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    user_duration = (end_time - start_time).total_seconds()
    
    frame_index = 0
    tracked_ids = set()
    track_history = {}
    
    # Frames Mínimos Dinâmicos dependendo da classe (pessoas/bikes somem rápido, carros são consistentes)
    def get_min_frames(class_name):
        if class_name == 'Pessoa':
            return 3  # Contar pessoas rapidamente antes que sejam ocultadas
        elif class_name in ['Bicicleta', 'Moto']:
            return 3  # Bicicletas (incluindo elétricas) e motos são rápidas, menor exigência
        return 8      # Contagem estrita para automóveis (evita clone de ID)

    # Objetos rastreados: 0:pessoa, 1:bicicleta, 2:carro, 3:moto, 5:ônibus, 7:caminhão
    vid_stride = 3
    results = model.track(
        source=video_path, 
        stream=True, 
        persist=True, 
        classes=[0, 1, 2, 3, 5, 7], 
        verbose=False,
        tracker=custom_tracker_path, # Usa o arquivo custom_bytetrack criado acima
        conf=0.35, # Confiança em 35% para não ignorar assinaturas de bicicletas elétricas
        iou=0.6,   # NMS em 60% previne que o modelo apague motos e bikes transitando muito perto de carros
        imgsz=640, # Retornou a 640 (padrão de alta precisão) para avistar bem bicicletas elétricas e distantes
        vid_stride=vid_stride # Analisa 1 a cada 3 frames (velocidade 3x maior)
    )
    
    # Mapeamento oficial dos itens
    class_map = {
        0: 'Pessoa',
        1: 'Bicicleta',
        2: 'Automóvel',
        3: 'Moto',
        5: 'Automóvel', # Ônibus
        7: 'Automóvel'  # Caminhão
    }

    for result in results:
        frame_index += vid_stride
        
        # Interpolação matemática para achar a hora exata dentro da duração que o usuário informou
        progress_ratio = frame_index / total_frames if total_frames > 0 else 0
        current_time = start_time + datetime.timedelta(seconds=user_duration * progress_ratio)
        
        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            track_ids = boxes.id.int().cpu().tolist()
            class_ids = boxes.cls.int().cpu().tolist()
            
            for t_id, c_id in zip(track_ids, class_ids):
                if c_id in class_map:
                    obj_type = class_map[c_id]
                    unique_id = f"{video_name}_{obj_type}_{t_id}"
                    
                    # Lógica de Persistência Temporal Analítica (Foco em precisão quase 100%)
                    if unique_id not in tracked_ids:
                        if unique_id not in track_history:
                            track_history[unique_id] = 0
                        track_history[unique_id] += 1
                        
                        dynamic_min = get_min_frames(obj_type)
                        
                        # Só valida definitivamente se o objeto for sustentando visualmente pelos frames necessários
                        if track_history[unique_id] >= dynamic_min:
                            tracked_ids.add(unique_id)
                            save_detection(video_name, obj_type, current_time.strftime("%Y-%m-%d %H:%M:%S"), t_id)
        
        # Gera o frame pintado com as caixinhas para exibir na tela do frontend
        annotated_frame = result.plot()
        annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        
        yield annotated_frame, frame_index, total_frames

    cap.release()
