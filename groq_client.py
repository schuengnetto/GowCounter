import os
from groq import Groq
from dotenv import load_dotenv

# Carregar variáveis de ambiente definidas no arquivo .env
load_dotenv()

def get_groq_client(api_key=None):
    """
    Retorna uma instância do cliente Groq.
    Tenta usar a chave passada por parâmetro ou, alternativamente, busca na variável de ambiente GROQ_API_KEY.
    """
    key = api_key or os.environ.get("GROQ_API_KEY")
    if not key:
        raise ValueError("Chave de API do Groq (GROQ_API_KEY) não encontrada. Configure-a no arquivo .env ou informe-a na barra lateral.")
    return Groq(api_key=key)

def analisar_video_atual(dados_video, api_key=None, model="llama-3.1-8b-instant"):
    """
    Gera um relatório descritivo e inteligente do tráfego detectado no vídeo recém-processado.
    
    Parâmetros:
      - dados_video (dict): Dicionário contendo o nome do vídeo e a quantidade de cada classe detectada.
                            Ex: {'video_name': 'rua_principal.mp4', 'Automóvel': 15, 'Pessoa': 3, ...}
      - api_key (str): Chave da API do Groq (opcional se configurada no .env)
      - model (str): Modelo do Groq a ser utilizado
    """
    try:
        client = get_groq_client(api_key)
    except ValueError as e:
        return f"Erro de Configuração: {str(e)}"

    video_name = dados_video.get("video_name", "Vídeo Processado")
    
    # Criar um resumo textual legível dos contadores
    contadores_txt = "\n".join([f"- {classe}: {quantidade}" for classe, quantidade in dados_video.items() if classe != "video_name"])
    
    prompt_sistema = (
        "Você é um engenheiro de tráfego e especialista em mobilidade urbana inteligente.\n"
        "Sua tarefa é analisar os resultados de contagem gerados por um sistema de visão computacional (YOLOv8)\n"
        "e fornecer um relatório executivo curto, claro e acionável em Português Brasil (pt-br).\n"
        "Evite generalidades e foque no perfil de fluxo indicado pelos números."
    )
    
    prompt_usuario = f"""
    Analise o tráfego do seguinte vídeo processado:
    Nome do Vídeo: {video_name}
    
    Resultados da contagem de objetos únicos detectados:
    {contadores_txt}
    
    Com base nesses dados, gere uma análise que inclua:
    1. **Resumo do Tráfego**: Uma leitura textual rápida do volume e proporção dos elementos detectados.
    2. **Perfil da Via**: Que tipo de comportamento de via esses números sugerem (ex: via comercial de pedestres, via arterial rápida, via compartilhada)?
    3. **Observações / Recomendações**: Sugestões de engenharia de tráfego ou melhorias com base nas detecções (se houver pedestres/bicicletas vs. muitos automóveis).
    
    Seja conciso, direto e profissional. Limite sua resposta a aproximadamente 3 parágrafos ou tópicos.
    """

    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": prompt_sistema},
                {"role": "user", "content": prompt_usuario}
            ],
            model=model,
            temperature=0.2, # Baixa temperatura para manter a análise focada nos dados
            max_tokens=800
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"Erro ao chamar a API do Groq: {str(e)}"

def gerar_insights_historicos(dados_historicos, data_filtrada=None, api_key=None, model="llama-3.1-8b-instant"):
    """
    Gera uma análise estatística e estratégica com base em dados históricos do banco.
    
    Parâmetros:
      - dados_historicos (str): Resumo formatado dos dados históricos em formato de texto.
      - data_filtrada (str): Data selecionada no filtro do dashboard (opcional).
      - api_key (str): Chave da API do Groq (opcional se configurada no .env)
      - model (str): Modelo do Groq a ser utilizado
    """
    try:
        client = get_groq_client(api_key)
    except ValueError as e:
        return f"Erro de Configuração: {str(e)}"

    contexto_data = f" para o dia {data_filtrada}" if data_filtrada else " de todo o período registrado"
    
    prompt_sistema = (
        "Você é um analista sênior de dados de transporte e planejamento urbano.\n"
        "Seu papel é analisar resumos estatísticos de tráfego, identificar padrões ocultos,\n"
        "horários de pico de modais específicos e sugerir intervenções de mobilidade urbana.\n"
        "Escreva em Português Brasil (pt-br) de forma muito bem explicada e detalhada."
    )
    
    prompt_usuario = f"""
    Analise os dados históricos de contagem de tráfego coletados{contexto_data}:
    
    {dados_historicos}
    
    Sua análise deve responder e detalhar os seguintes pontos:
    1. **Identificação de Padrões e Picos**: Quais são os horários e modais mais expressivos? Há algum pico destacado?
    2. **Análise de Convivência e Segurança Viária**: Como pedestres, bicicletas, motos e automóveis dividem esse espaço? Existe risco aparente de conflito ou gargalo de trânsito?
    3. **Diretrizes e Recomendações de Mobilidade**: Forneça propostas práticas baseadas nas estatísticas apresentadas (ex: necessidade de ciclofaixa, faixas de pedestre elevadas, ajustes de semáforos, fiscalização, etc.).
    
    Apresente sua resposta com títulos claros e uma formatação agradável para exibição em markdown.
    """

    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": prompt_sistema},
                {"role": "user", "content": prompt_usuario}
            ],
            model=model,
            temperature=0.3,
            max_tokens=1200
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"Erro ao chamar a API do Groq: {str(e)}"

def responder_pergunta_chat(pergunta, historico_chat, dados_contexto, api_key=None, model="llama-3.1-8b-instant"):
    """
    Mantém uma conversa estilo chat respondendo a perguntas do usuário baseando-se nas detecções do sistema.
    
    Parâmetros:
      - pergunta (str): A pergunta atual do usuário.
      - historico_chat (list): Lista de mensagens anteriores do chat no formato [{'role': 'user'|'assistant', 'content': '...'}]
      - dados_contexto (str): Dados atuais do banco de dados (resumos, contagens) para servir de contexto de conhecimento para o modelo.
      - api_key (str): Chave da API do Groq
      - model (str): Modelo a ser usado
    """
    try:
        client = get_groq_client(api_key)
    except ValueError as e:
        return f"Erro de Configuração: {str(e)}"

    prompt_sistema = f"""Você é o Assistente Virtual do GowCounter, um chatbot de inteligência artificial acoplado a um sistema de contagem de tráfego inteligente.
Sua missão é ajudar o usuário a extrair informações úteis dos dados coletados pelo banco de dados SQLite do sistema.

Você tem acesso aos seguintes dados resumidos do banco de dados para responder às perguntas do usuário:
---
CONTEXTO DOS DADOS DETECTADOS:
{dados_contexto}
---

Instruções importantes:
1. Responda apenas com base nas informações fornecidas no contexto dos dados e na conversa. Se não souber a resposta ou se ela não estiver nos dados, informe que não possui esse registro no banco.
2. Seja prestativo, educado e responda em Português Brasil (pt-br).
3. Se o usuário perguntar algo fora do escopo de tráfego, responda educadamente que seu foco é analisar as detecções do GowCounter.
4. Formate suas respostas usando tabelas ou tópicos sempre que facilitar a visualização de números.
"""

    messages = [{"role": "system", "content": prompt_sistema}]
    
    # Adiciona o histórico de chat recente
    for msg in historico_chat:
        messages.append({"role": msg["role"], "content": msg["content"]})
        
    # Adiciona a pergunta atual
    messages.append({"role": "user", "content": pergunta})

    try:
        chat_completion = client.chat.completions.create(
            messages=messages,
            model=model,
            temperature=0.3,
            max_tokens=800
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"Erro ao chamar a API do Groq: {str(e)}"

def gerar_sql_para_pergunta(pergunta, historico_chat, api_key=None, model="llama-3.1-8b-instant"):
    """
    Traduz uma pergunta do usuário em linguagem natural sobre o tráfego em uma consulta SQLite (SELECT) válida.
    Retorna apenas a query SQL limpa. Se a pergunta for apenas um cumprimento ou não exigir dados do banco, retorna 'NONE'.
    """
    try:
        client = get_groq_client(api_key)
    except ValueError as e:
        return f"Erro de Configuração: {str(e)}"

    prompt_sistema = """Você é um especialista em banco de dados SQLite que traduz perguntas em linguagem natural para consultas SQL válidas.
Sua única saída deve ser a consulta SQL, sem nenhuma introdução, markdown de código (como ```sql ou ```), ou explicações adicionais.

ESQUEMA DA TABELA:
A única tabela no banco de dados se chama `detections` e possui as seguintes colunas:
- `id` TEXT PRIMARY KEY (ID único gerado por vídeo, classe e ID do rastreamento)
- `video_name` TEXT (o nome do arquivo do vídeo que foi processado, ex: "rua_1.mp4")
- `class_name` TEXT (o tipo de objeto detectado. Valores estritos no banco: 'Automóvel', 'Moto', 'Bicicleta', 'Pessoa')
- `timestamp` DATETIME (a data e hora em que o objeto foi registrado, no formato de string "YYYY-MM-DD HH:MM:SS")
- `track_id` INTEGER (o identificador sequencial gerado pelo rastreador de objetos)

REGRAS IMPORTANTES DO SQLITE:
1. Para filtrar por data (sem hora), use: `strftime('%Y-%m-%d', timestamp) = 'AAAA-MM-DD'` ou `date(timestamp) = 'AAAA-MM-DD'`.
2. Para extrair a hora do dia, use: `strftime('%H', timestamp)` ou `strftime('%H:00', timestamp)`.
3. Para obter o total de objetos únicos detectados, use `COUNT(*)` ou `COUNT(DISTINCT id)`.
4. As strings no WHERE são case-sensitive. Exemplo: `class_name = 'Automóvel'` (e não 'automovel' ou 'carro').
5. Faça apenas consultas do tipo SELECT. Nunca gere INSERT, UPDATE, DELETE, DROP ou ALTER.
6. Se a pergunta do usuário não exigir uma consulta ao banco (ex: "Olá", "Quem é você?", "Como você funciona?"), responda apenas com a palavra 'NONE'.

⚠️ CRÍTICO: NÃO ANINHE FUNÇÕES AGREGADAS
- É proibido usar construções como MAX(COUNT(*)), MAX(COUNT(id)), SUM(COUNT(*)) ou similares. Isso gera erro de sintaxe.
- Para encontrar o período/classe com MAIOR ou MENOR volume (ex: "quando passou mais pedestres?", "qual horário de pico de carros?"), agrupe os dados (GROUP BY), ordene-os (ORDER BY contagem DESC ou ASC) e limite a um único resultado (LIMIT 1).
  * Exemplo Correto para "dia com mais pedestres":
    `SELECT strftime('%Y-%m-%d', timestamp) as data, COUNT(*) as total FROM detections WHERE class_name = 'Pessoa' GROUP BY data ORDER BY total DESC LIMIT 1`
  * Exemplo Correto para "horário de pico de automóveis":
    `SELECT strftime('%H:00', timestamp) as hora, COUNT(*) as total FROM detections WHERE class_name = 'Automóvel' GROUP BY hora ORDER BY total DESC LIMIT 1`

Gere a consulta SQL de forma eficiente e sem formatações extras.
"""

    messages = [{"role": "system", "content": prompt_sistema}]
    
    # Passa o histórico recente para entender contexto de pronomes (ex: "e ontem?")
    for msg in historico_chat[-4:]: # Últimas 4 mensagens para manter contexto sem sobrecarregar
        messages.append({"role": msg["role"], "content": msg["content"]})
        
    messages.append({"role": "user", "content": pergunta})

    try:
        chat_completion = client.chat.completions.create(
            messages=messages,
            model=model,
            temperature=0.0, # Temperatura 0 para garantir a precisão máxima na sintaxe do SQL
            max_tokens=300
        )
        query = chat_completion.choices[0].message.content.strip()
        # Limpar possíveis blocos markdown que o modelo insista em colocar
        if query.startswith("```"):
            query = query.replace("```sql", "").replace("```", "").strip()
        return query
    except Exception as e:
        return f"Erro ao gerar SQL: {str(e)}"

def sintetizar_resposta_com_dados(pergunta, sql_query, sql_result, historico_chat, api_key=None, model="llama-3.1-8b-instant"):
    """
    Recebe a pergunta do usuário, a query executada no banco e o seu resultado, e formula uma resposta
    em linguagem natural amigável em português Brasil.
    """
    try:
        client = get_groq_client(api_key)
    except ValueError as e:
        return f"Erro de Configuração: {str(e)}"

    prompt_sistema = """Você é o Assistente Virtual do GowCounter, um chatbot de inteligência artificial de tráfego.
Sua missão é explicar os resultados obtidos do banco de dados SQLite de forma clara, amigável e profissional para o usuário.

INFORMAÇÕES DISPONÍVEIS:
- Pergunta original do usuário: {pergunta}
- Consulta SQL executada para buscar os dados: {sql_query}
- Resultado bruto do banco de dados: {sql_result}

INSTRUÇÕES DE RESPOSTA:
1. Responda em Português Brasil (pt-br) de forma natural e direta.
2. Interprete os números obtidos no resultado do banco. Se o resultado estiver vazio, informe educadamente que não há registros correspondentes no banco de dados.
3. Se a query SQL retornou uma tabela ou múltiplos valores, formate a resposta usando listas ou tabelas em Markdown para facilitar a leitura.
4. Mantenha um tom profissional de especialista em mobilidade urbana.
5. Evite citar detalhes técnicos da query SQL (como nomes de colunas do banco) a menos que faça sentido para explicar o dado. Concentre-se no resultado prático.
"""

    prompt_usuario = f"""
    Pergunta do Usuário: {pergunta}
    Query SQL Executada: {sql_query}
    Resultado do Banco de Dados: {sql_result}
    """

    messages = [{"role": "system", "content": prompt_sistema}]
    
    # Adicionar histórico recente
    for msg in historico_chat[-4:]:
        messages.append({"role": msg["role"], "content": msg["content"]})
        
    messages.append({"role": "user", "content": prompt_usuario})

    try:
        chat_completion = client.chat.completions.create(
            messages=messages,
            model=model,
            temperature=0.3,
            max_tokens=800
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"Erro ao sintetizar resposta: {str(e)}"

