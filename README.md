# 🚦 GowCounter — Análise Inteligente de Tráfego Viário com IA

[![Python Version](https://img.shields.io/badge/python-3.8%20%7C%203.9%20%7C%203.10%20%7C%203.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00F0FF?logo=ultralytics)](https://ultralytics.com/)
[![Groq API](https://img.shields.io/badge/Groq%20IA-LPU%20Inference-FF007F?logo=groq)](https://groq.com/)
[![SQLite](https://img.shields.io/badge/SQLite-Database-003B57?logo=sqlite&logoColor=white)](https://sqlite.org/)

O **GowCounter** é uma plataforma analítica web moderna e inteligente projetada para o processamento de gravações em vídeo e contagem estatística e rastreamento de veículos (automóveis, motocicletas) e pedestres (pessoas, bicicletas). 

Com uma interface moderna, o sistema combina o poder de redes neurais convolucionais de visão computacional (**YOLOv8**), persistência de rastreamento temporal (**ByteTrack**) e a velocidade extrema de inferência em LLMs da **Groq API** (usando modelos como Llama-3.1 via Text-to-SQL) para oferecer insights acionáveis de mobilidade urbana e engenharia de tráfego.

---

## 📌 Funcionalidades Principais

```mermaid
graph TD
    A[Vídeo Local da Via] --> B[Inferência YOLOv8 & ByteTrack]
    B -->|Filtro & Persistência| C[Inserção no SQLite database]
    C --> D[Streamlit Dashboard Interativo]
    C -->|Leitura de Dados| E[Assistente IA do Groq]
    E -->|Text-to-SQL| F[Respostas de Mobilidade Viária]
```

### 👁️ Visão Computacional & Rastreamento Avançado
* **Detecção Otimizada de Classes:** Mapeamento específico e preciso calibrado para cenários urbanos: *Automóveis*, *Motocicletas*, *Bicicletas* e *Pedestres (Pessoas)*.
* **Tracker ByteTrack Integrado:** Previne a contagem duplicada ou perda de rastros decorrente de oclusões parciais temporárias (como um pedestre passando atrás de um carro estacionado).
* **Filtros Temporais Dinâmicos:**
  * **Automóveis:** Exigem pelo menos **8 frames** de sustentação visual contínua para validação (alta segurança contra ruídos visuais).
  * **Pessoas, Bikes e Motos:** Validadas rapidamente com **3 frames** para compensar passagens velozes ou silhuetas menores.

### 🧠 Inteligência Artificial (Groq IA)
* **Relatório Pós-Processamento:** Um diagnóstico analítico é disparado no instante em que o vídeo finaliza o escaneamento, gerando um resumo textual sobre o perfil da via.
* **Estudo de Mobilidade e Insights:** O painel consolida as estatísticas do dia selecionado e o Groq gera propostas urbanísticas práticas (como a sugestão de implementação de ciclofaixas ou redutores de velocidade).
* **Assistente IA de Tráfego (Chatbot Text-to-SQL):** Um chat inteligente onde você pode fazer perguntas abertas. O chatbot traduz sua pergunta em uma query SQLite válida em tempo real, executa-a de forma segura e responde sintetizando os resultados reais do banco de dados.

### 📊 Painel de Controle e Histórico
* **KPIs Individuais:** Exibição rápida e limpa de contagens diárias por tipo de modal.
* **Gráficos Dinâmicos (Plotly):** Curvas de fluxo de tráfego por hora e gráficos donut de fatiamento modal.
* **SQLite Integrado:** Banco de dados local persistente e automatizado (`gowcounter.db`).

---

## 📁 Arquitetura de Software e Estrutura do Projeto

O sistema é modularizado, garantindo fácil manutenção e legibilidade do código:

* [app.py](file:///c:/Arquivos%20Rubens/projetosPessoais/GowConter/app.py): Ponto de entrada do sistema. Gerencia toda a interface web, estilização CSS personalizada, estados de sessão de chat, seleção de modelos e controle das abas de navegação no Streamlit.
* [video_processor.py](file:///c:/Arquivos%20Rubens/projetosPessoais/GowConter/video_processor.py): Gerencia a leitura de frames de vídeo via OpenCV, aplica inferências com YOLOv8, configura e executa o ByteTrack (`custom_bytetrack.yaml`) e realiza a interpolação temporal das marcações de horário das detecções.
* [database.py](file:///c:/Arquivos%20Rubens/projetosPessoais/GowConter/database.py): Interface com o banco SQLite. Cria as tabelas, salva as detecções filtradas e possui funções de agregação que preparam e consultam os dados de forma otimizada para o Groq.
* [groq_client.py](file:///c:/Arquivos%20Rubens/projetosPessoais/GowConter/groq_client.py): Módulo integrador com o SDK do Groq. Contém as instruções de prompts de sistema estruturados para geração de relatórios de tráfego, estudo de mobilidade e a mecânica de tradução Text-to-SQL do assistente virtual.

---

## 🚀 Como Instalar e Rodar o Projeto

### Pré-requisitos
Certifique-se de possuir o **Python 3.8 ou superior** instalado em seu sistema operacional.

### Passo 1: Clonar ou Baixar o Repositório
Faça o download do código-fonte e extraia-o em um diretório de sua escolha, ou execute no terminal:
```bash
git clone <url-do-repositorio>
cd GowConter
```

### Passo 2: Criar e Ativar um Ambiente Virtual (Recomendado)
Para evitar conflitos de dependências, crie um ambiente Python isolado:

* **Windows (PowerShell):**
  ```powershell
  python -m venv venv
  .\venv\Scripts\Activate.ps1
  ```
* **Linux/macOS:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

### Passo 3: Instalar as Dependências
Instale todos os frameworks necessários listados no gerenciador de pacotes:
```bash
pip install -r requirements.txt
```

### Passo 4: Configurar a Chave da API do Groq (Opcional)
Para habilitar os recursos inteligentes e o chatbot, crie um arquivo chamado `.env` na raiz do projeto:
```env
GROQ_API_KEY=gsk_sua_chave_real_da_api_do_groq_aqui
```
> **Nota:** Caso opte por não criar o arquivo `.env`, você poderá digitar sua chave da API diretamente no painel web, na barra lateral esquerda da aplicação.

### Passo 5: Iniciar o GowCounter
Inicie o servidor de desenvolvimento local da aplicação:
```bash
streamlit run app.py
```
A aplicação iniciará automaticamente e estará acessível em seu navegador pelo endereço local padrão: **`http://localhost:8501`**.

---

## 📖 Manual do Usuário e Fluxo de Utilização

### 1. Processamento e Mapeamento de Vídeo
1. Vá até a página **Processamento de Vídeo** no menu lateral.
2. Defina os horários de início e término reais da gravação (isso é essencial para a IA interpolar e marcar a que horas exatas cada pedestre ou veículo cruzou a via).
3. Faça o upload do vídeo da via pública.
4. Clique em **Iniciar Processamento Inteligente** e acompanhe a barra de progresso. Os frames processados serão exibidos em tempo real.
5. Se configurado com a chave do Groq, um **Relatório de Tráfego Inteligente** em ciano neon será renderizado no rodapé ao concluir.

### 2. Painel Estratégico de Tráfego
1. Vá até a aba **Dashboard de Resultados**.
2. Filtre os dados no calendário lateral selecionando o dia que você deseja explorar.
3. Observe os KPIs (Automóveis, Motos, Bicicletas e Pedestres), o gráfico de linha de tráfego por hora e a distribuição em formato donut.
4. No rodapé, clique em **Gerar Análise Estratégica do Dia** para obter um estudo de mobilidade urbana com recomendações personalizadas geradas pela IA.

### 3. Assistente IA de Tráfego (Chat de BI)
1. Vá até a página **Assistente IA de Tráfego**.
2. Faça perguntas sobre qualquer dado do banco usando linguagem natural.
3. **Exemplos de Perguntas para Testar:**
   * *"Quantas motos passaram no total de todos os vídeos?"*
   * *"Qual foi a hora de pico de automóveis no dia 16/06/2026?"*
   * *"Escreva um parágrafo resumindo as contagens do vídeo 'rua_principal.mp4'."*
   * *"Crie uma tabela com a distribuição de bicicletas e pedestres detectados por vídeo."*
4. O robô irá gerar uma consulta SQL dinâmica, mostrará a query na tela e trará a resposta textual baseada nos dados exatos.

---

## 🛠️ Ajustes Finos (Para Desenvolvedores)

Se desejar alterar a sensibilidade de rastreamento do ByteTrack, edite o arquivo [custom_bytetrack.yaml](file:///c:/Arquivos%20Rubens/projetosPessoais/GowConter/custom_bytetrack.yaml):
* `track_high_thresh`: Limiar de confiança para iniciar rastreamentos de alta qualidade.
* `track_buffer`: Memória temporal do objeto. Por padrão, está em `120` frames (mantém o ID de um objeto que desaparece de vista por até 4 segundos se o vídeo estiver a 30fps).

Para ajustar os requisitos de persistência em frames de cada tipo de veículo/pedestre, basta modificar a função `get_min_frames` contida no script [video_processor.py](file:///c:/Arquivos%20Rubens/projetosPessoais/GowConter/video_processor.py).
