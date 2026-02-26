import os
import time
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import google.generativeai as genai
from dotenv import load_dotenv
from pydantic import BaseModel

# Configurações Iniciais
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("A chave GEMINI_API_KEY não foi encontrada no arquivo .env")

genai.configure(api_key=API_KEY)

app = FastAPI(title="TikTok Ads Video Analyzer")

# Configurar CORS para permitir o frontend no Netlify (ou local)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Na produção do Netlify mudaremos isso para a URL correta
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AnalysisResponse(BaseModel):
    status: str
    result: str

# Carregar o prompt base
PROMPT_PATH = os.path.join(os.path.dirname(__file__), "tiktok_prompt.txt")
try:
    with open(PROMPT_PATH, "r", encoding="utf-8") as f:
        TIKTOK_PROMPT = f.read()
except FileNotFoundError:
    raise ValueError(f"O arquivo {PROMPT_PATH} não foi encontrado.")

@app.get("/")
def read_root():
    return {"message": "Bem-vindo à API do Analisador de Vídeos do TikTok!"}

@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_video(video: UploadFile = File(...)):
    if not video.filename.endswith(('.mp4', '.mov', '.avi', '.webm')):
        raise HTTPException(status_code=400, detail="Formato de arquivo inválido. Envie um vídeo.")
    
    # Salvar o vídeo temporariamente para o upload no Gemini
    temp_file_path = f"temp_{video.filename}"
    try:
        with open(temp_file_path, "wb") as f:
            f.write(await video.read())
        
        print(f"[{time.strftime('%X')}] Iniciando Upload do Vídeo para o Gemini API: {temp_file_path}")
        
        # Faz o upload do arquivo para a API do Gemini
        video_file = genai.upload_file(path=temp_file_path)
        
        # Aguardar o processamento do vídeo no servidor do Google
        while video_file.state.name == "PROCESSING":
            print(f"[{time.strftime('%X')}] Processando vídeo no Gemini... Aguarde.")
            time.sleep(5)
            # Recarrega o status do arquivo
            video_file = genai.get_file(video_file.name)
            
        if video_file.state.name == "FAILED":
            raise HTTPException(status_code=500, detail="O processamento do vídeo no Gemini falhou.")

        print(f"[{time.strftime('%X')}] Vídeo pronto. Iniciando a Análise com o modelo gemini-1.5-pro...")
        
        # Criação do modelo (Usar gemini-1.5-pro para suportar multimídia como videos)
        model = genai.GenerativeModel(model_name="gemini-1.5-pro")
        
        # Gerar o conteúdo enviando o vídeo + o nosso mega prompt do TikTok Ads
        response = model.generate_content([video_file, TIKTOK_PROMPT])
        
        # Deletar o arquivo do servidor do Gemini após a análise para economizar espaço
        genai.delete_file(video_file.name)
        
        return AnalysisResponse(status="success", result=response.text)
        
    except Exception as e:
        print(f"Erro na análise: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Sempre apagar o arquivo de vídeo local independentemente do resultado
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
