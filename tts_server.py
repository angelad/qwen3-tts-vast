import io
import os
import re
import threading
from typing import Optional

import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from qwen_tts import Qwen3TTSModel

MODEL_ID = os.environ.get('QWEN_TTS_MODEL', 'Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign')

SHIRO_ES_INSTRUCT = (
    'Voz estrictamente femenina de mujer joven mexicana de 22 años, tono dulce, ligero y agudo, '
    'cálida, cariñosa, expresiva y con respiración suave natural, hablando en español nativo de México con pronunciación clara.'
)
SHIRO_WHISPER_ES_INSTRUCT = (
    'Exactamente la misma voz femenina joven mexicana de 22 años, timbre femenino ligero y agudo, '
    'hablando en un susurro muy suave e íntimo cerca del micrófono como pensamientos internos en español nativo de México, '
    'nunca voz grave ni masculina.'
)
ORPHIE_ES_INSTRUCT = (
    'Voz estrictamente femenina de mujer joven latinoamericana de 21 años, tono dulce, brillante y agudo, '
    'tierna, algo tímida y expresiva, hablando en español latinoamericano nativo.'
)
ORPHIE_WHISPER_ES_INSTRUCT = (
    'Exactamente la misma voz femenina joven latinoamericana de 21 años, timbre femenino ligero y agudo, '
    'susurro suave e íntimo cerca del micrófono en español latinoamericano nativo, nunca voz grave ni masculina.'
)
NARRATOR_ES_INSTRUCT = (
    'Voz masculina adulta cálida, serena y suave de narrador mexicano, pronunciación clara en español nativo de México.'
)
SHIRO_EN_INSTRUCT = (
    'Strictly young 22-year-old woman, light feminine higher-pitched sweet voice, '
    'warm, slightly shy, affectionate and expressive with natural soft breathing, '
    'natural American English accent, never deep or masculine.'
)
SHIRO_WHISPER_EN_INSTRUCT = (
    'Exact same young 22-year-old woman voice as Shiro, light feminine higher-pitched timbre, '
    'very soft close-to-mic whispered inner thoughts, gentle, intimate and hushed in natural American English, '
    'never deep or masculine.'
)

VOICE_PROFILES = {
    'shiro': {'language': 'Spanish', 'instruct': SHIRO_ES_INSTRUCT},
    'shiro-es': {'language': 'Spanish', 'instruct': SHIRO_ES_INSTRUCT},
    'shiro-whisper': {'language': 'Spanish', 'instruct': SHIRO_WHISPER_ES_INSTRUCT},
    'whisper': {'language': 'Spanish', 'instruct': SHIRO_WHISPER_ES_INSTRUCT},
    'orphie': {'language': 'Spanish', 'instruct': ORPHIE_ES_INSTRUCT},
    'orphie-es': {'language': 'Spanish', 'instruct': ORPHIE_ES_INSTRUCT},
    'orphie-whisper': {'language': 'Spanish', 'instruct': ORPHIE_WHISPER_ES_INSTRUCT},
    'narrator': {'language': 'Spanish', 'instruct': NARRATOR_ES_INSTRUCT},
    'narrator-es': {'language': 'Spanish', 'instruct': NARRATOR_ES_INSTRUCT},
    'shiro-en': {'language': 'English', 'instruct': SHIRO_EN_INSTRUCT},
    'shiro-whisper-en': {'language': 'English', 'instruct': SHIRO_WHISPER_EN_INSTRUCT},
}

EMOTION_MAP_ES = {
    'whispering': 'susurrando suave e íntimamente cerca del micrófono',
    'whispers': 'susurrando suavemente',
    'soft': 'hablando con voz suave y tierna',
    'nervous': 'hablando con nerviosismo y ligera duda',
    'sighs': 'con un suspiro cálido y audible',
    'gasps': 'con un suave jadeo de sorpresa o emoción',
    'giggles': 'con una risita ligera y juguetona',
    'laughs': 'riendo con calidez mientras habla',
    'chuckles': 'con una risa suave por lo bajo',
    'happy': 'con tono alegre y sonriente',
    'excited': 'hablando con entusiasmo y energía',
    'surprised': 'sonando genuinamente sorprendida',
    'sad': 'hablando suave con tierna tristeza',
    'trembling': 'con la voz temblando ligeramente de emoción',
    'sarcastic': 'hablando con sarcasmo suave y juguetón',
    'crying': 'con la voz entrecortada por emoción suave',
}

EMOTION_MAP_EN = {
    'whispering': 'whispering softly and intimately close to the mic',
    'whispers': 'whispering softly',
    'soft': 'speaking softly and tenderly',
    'nervous': 'speaking nervously with slight hesitation',
    'sighs': 'with a gentle audible sigh and warm breath',
    'gasps': 'with a sudden soft gasp of surprise or emotion',
    'giggles': 'with a light, playful giggle',
    'laughs': 'laughing warmly while speaking',
    'chuckles': 'with a soft chuckle',
    'happy': 'with a cheerful, smiling tone',
    'excited': 'speaking excitedly with bright energy',
    'surprised': 'sounding genuinely surprised',
    'sad': 'speaking softly with tender sadness',
    'trembling': 'voice trembling slightly with deep emotion',
    'sarcastic': 'speaking with dry, playful sarcasm',
    'crying': 'voice choked with soft emotion',
}

app = FastAPI(title='Qwen3-TTS VoiceDesign Worker')
_lock = threading.Lock()
_model = None


def get_model():
    global _model
    if _model is None:
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        _model = Qwen3TTSModel.from_pretrained(
            MODEL_ID,
            device_map=device,
            dtype=dtype,
            attn_implementation='sdpa',
        )
    return _model


def resolve_language(explicit_lang: Optional[str], profile_lang: str) -> str:
    if explicit_lang:
        norm = explicit_lang.strip().lower()
        if norm in ('spanish', 'es', 'español', 'espanol'):
            return 'Spanish'
        if norm in ('english', 'en', 'inglés', 'ingles'):
            return 'English'
    return profile_lang or 'Spanish'


def extract_emotion_cues(text: str, lang: str) -> tuple[str, list[str]]:
    cues: list[str] = []
    emotion_map = EMOTION_MAP_ES if lang == 'Spanish' else EMOTION_MAP_EN

    def _repl(match):
        tag = match.group(1).strip().lower()
        if tag in emotion_map:
            cues.append(emotion_map[tag])
        elif tag:
            cues.append(tag)
        return ''

    cleaned = re.sub(r'\[([^\]]{1,40})\]', _repl, text or '')
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned, cues


class SpeechRequest(BaseModel):
    input: str
    voice: str = 'shiro'
    instructions: Optional[str] = None
    language: Optional[str] = None
    speed: Optional[float] = 1.0
    response_format: Optional[str] = 'wav'


@app.on_event('startup')
def warmup():
    get_model()
    print('Qwen3-TTS ready', flush=True)


@app.get('/health')
def health():
    return {'ok': True, 'model': MODEL_ID, 'profiles': list(VOICE_PROFILES.keys())}


@app.post('/v1/audio/speech')
def synthesize(req: SpeechRequest):
    profile = VOICE_PROFILES.get((req.voice or 'shiro').strip().lower(), VOICE_PROFILES['shiro'])
    lang = resolve_language(req.language, profile['language'])

    cleaned_text, cues = extract_emotion_cues(req.input, lang)
    if not cleaned_text:
        raise HTTPException(status_code=400, detail='Empty input text')

    instruct_parts = [profile['instruct']]
    if req.instructions:
        instruct_parts.append(req.instructions.strip())
    if cues:
        prefix = 'Estilo al hablar: ' if lang == 'Spanish' else 'Delivery style: '
        instruct_parts.append(prefix + ', '.join(dict.fromkeys(cues)) + '.')

    instruct = ' '.join(instruct_parts)

    with _lock:
        model = get_model()
        wavs, sr = model.generate_voice_design(
            text=cleaned_text,
            language=lang,
            instruct=instruct,
        )

    buf = io.BytesIO()
    sf.write(buf, wavs[0], sr, format='WAV')
    return Response(content=buf.getvalue(), media_type='audio/wav')


if __name__ == '__main__':
    port = int(os.environ.get('MODEL_PORT', '8000'))
    uvicorn.run(app, host='0.0.0.0', port=port, log_level='info')
