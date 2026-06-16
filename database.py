import sqlite3
import pandas as pd
import os

DB_NAME = "gowcounter.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS detections (
            id TEXT PRIMARY KEY,
            video_name TEXT,
            class_name TEXT,
            timestamp DATETIME,
            track_id INTEGER
        )
    ''')
    conn.commit()
    conn.close()

def save_detection(video_name, class_name, timestamp, track_id):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    # Usa IGNORE para evitar falhas caso a IA tente inserir exatamente a mesma pessoa/carro duas vezes
    cursor.execute('''
        INSERT OR IGNORE INTO detections (id, video_name, class_name, timestamp, track_id)
        VALUES (?, ?, ?, ?, ?)
    ''', (f"{video_name}_{class_name}_{track_id}", video_name, class_name, timestamp, track_id))
    conn.commit()
    conn.close()

def get_all_detections():
    if not os.path.exists(DB_NAME):
        return pd.DataFrame()
    conn = sqlite3.connect(DB_NAME)
    try:
        df = pd.read_sql_query("SELECT * FROM detections", conn)
    except Exception:
        df = pd.DataFrame() # Retorna dataframe vazio caso haja erro de formato nas tabelas
    conn.close()
    return df

def get_aggregated_detections_by_video(video_name):
    """
    Retorna as contagens consolidadas de classes para um vídeo específico.
    Utilizado no pós-processamento imediato para gerar o relatório do Groq.
    """
    if not os.path.exists(DB_NAME):
        return {}
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT class_name, COUNT(*) 
        FROM detections 
        WHERE video_name = ? 
        GROUP BY class_name
    ''', (video_name,))
    rows = cursor.fetchall()
    conn.close()
    
    resumo = {"video_name": video_name}
    for row in rows:
        resumo[row[0]] = row[1]
    return resumo

def get_aggregated_detections_for_groq(date_str=None):
    """
    Retorna uma string estruturada contendo o resumo dos dados de tráfego,
    agrupados por dia, hora e tipo de veículo/pedestre.
    Se date_str for informada (formato 'YYYY-MM-DD'), filtra apenas para esse dia.
    """
    if not os.path.exists(DB_NAME):
        return "Nenhum dado cadastrado no sistema até o momento."
        
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    # 1. Obter total por classes
    if date_str:
        cursor.execute('''
            SELECT class_name, COUNT(*) 
            FROM detections 
            WHERE strftime('%Y-%m-%d', timestamp) = ?
            GROUP BY class_name
        ''', (date_str,))
    else:
        cursor.execute('''
            SELECT class_name, COUNT(*) 
            FROM detections 
            GROUP BY class_name
        ''')
    totais = cursor.fetchall()
    
    # 2. Obter picos por hora (distribuição horária)
    if date_str:
        cursor.execute('''
            SELECT strftime('%H', timestamp) as hora, class_name, COUNT(*)
            FROM detections
            WHERE strftime('%Y-%m-%d', timestamp) = ?
            GROUP BY hora, class_name
            ORDER BY hora ASC, class_name
        ''', (date_str,))
    else:
        cursor.execute('''
            SELECT strftime('%H', timestamp) as hora, class_name, COUNT(*)
            FROM detections
            GROUP BY hora, class_name
            ORDER BY hora ASC, class_name
        ''')
    distribuicao_horaria = cursor.fetchall()
    
    # 3. Obter os vídeos analisados no período
    if date_str:
        cursor.execute('''
            SELECT DISTINCT video_name 
            FROM detections 
            WHERE strftime('%Y-%m-%d', timestamp) = ?
        ''', (date_str,))
    else:
        cursor.execute('''
            SELECT DISTINCT video_name 
            FROM detections
        ''')
    videos = [row[0] for row in cursor.fetchall()]
    conn.close()
    
    if not totais:
        return "Nenhum tráfego foi registrado no período selecionado."
        
    # Formatação da string de retorno
    linhas = []
    linhas.append("### Resumo Geral do Período:")
    for class_name, count in totais:
        linhas.append(f"- **{class_name}**: {count} detecções únicas")
        
    linhas.append("\n### Vídeos Processados no Período:")
    for v in videos:
        linhas.append(f"- {v}")
        
    linhas.append("\n### Distribuição do Fluxo por Hora:")
    # Agrupar distribuição por hora para ficar mais visual
    dados_por_hora = {}
    for hora, class_name, count in distribuicao_horaria:
        hora_label = f"{hora}:00h - {hora}:59h"
        if hora_label not in dados_por_hora:
            dados_por_hora[hora_label] = []
        dados_por_hora[hora_label].append(f"{class_name}: {count}")
        
    for hora_label, classes in dados_por_hora.items():
        linhas.append(f"- **{hora_label}**: {', '.join(classes)}")
        
    return "\n".join(linhas)

def execute_read_query(query_sql):
    """
    Executa de forma segura uma consulta SQL (apenas SELECT) no banco de dados SQLite
    e retorna o resultado estruturado em formato textual (DataFrame convertida em string).
    Isso é usado pelo Assistente IA de Tráfego para buscar dados em tempo real.
    """
    query_upper = query_sql.upper().strip()
    
    # Se for nulo ou instruído a ignorar, retorna aviso correspondente
    if not query_sql or query_upper == "NONE":
        return "Nenhuma consulta viária foi gerada ou necessária para esta pergunta."
        
    # Lista de palavras-chave proibidas para mitigar injeção de SQL ou acidentes de exclusão/escrita
    palavras_proibidas = ["INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "REPLACE", "TRUNCATE"]
    for palavra in palavras_proibidas:
        if palavra in query_upper:
            raise ValueError(f"Operação não autorizada: A operação '{palavra}' não é permitida por motivos de segurança.")
            
    # Garante que a consulta seja estritamente de leitura (SELECT)
    if not query_upper.startswith("SELECT"):
        raise ValueError("Operação inválida: Apenas consultas de seleção e leitura (SELECT) são permitidas.")
        
    if not os.path.exists(DB_NAME):
        return "O banco de dados SQLite 'gowcounter.db' não foi encontrado."
        
    conn = sqlite3.connect(DB_NAME)
    try:
        # Usa pandas para rodar a query e carregar direto no Dataframe
        df = pd.read_sql_query(query_sql, conn)
        if df.empty:
            result_str = "Nenhum registro encontrado correspondente aos parâmetros pesquisados."
        else:
            # Formata o DataFrame como string compacta e legível para a IA interpretar
            result_str = df.to_string(index=False)
    except Exception as e:
        result_str = f"Erro na execução da consulta SQL: {str(e)}"
    finally:
        conn.close()
        
    return result_str
