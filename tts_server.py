import io
import os
import re
import threading
from typing import Optional

import numpy as np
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

WHISPER_PAIR = {
    'shiro': 'shiro-whisper',
    'shiro-es': 'shiro-whisper',
    'orphie': 'orphie-whisper',
    'orphie-es': 'orphie-whisper',
    'shiro-en': 'shiro-whisper-en',
}

EMOTION_MAP_ES = {
    # Spanish tags
    'susurro': 'susurrando suave e íntimamente cerca del micrófono',
    'susurrando': 'susurrando suave e íntimamente cerca del micrófono',
    'suave': 'hablando con voz suave y tierna',
    'nerviosa': 'hablando con nerviosismo y ligera duda',
    'nervioso': 'hablando con nerviosismo y ligera duda',
    'suspira': 'con un suspiro cálido y audible',
    'jadea': 'con un suave jadeo de sorpresa o emoción',
    'risita': 'con una risita ligera y juguetona',
    'ríe': 'riendo con calidez mientras habla',
    'rie': 'riendo con calidez mientras habla',
    'carcajada': 'con una risa cálida y espontánea',
    'feliz': 'con tono alegre y sonriente',
    'emocionada': 'hablando con entusiasmo y energía',
    'sorprendida': 'sonando genuinamente sorprendida',
    'triste': 'hablando suave con tierna tristeza',
    'temblando': 'con la voz temblando ligeramente de emoción',
    'sarcástica': 'hablando con sarcasmo suave y juguetón',
    'sarcastica': 'hablando con sarcasmo suave y juguetón',
    'llorando': 'con la voz entrecortada por emoción suave',
    'coqueta': 'hablando con tono coqueto, dulce y juguetón',
    'tímida': 'hablando con dulzura y ligera timidez',
    'timida': 'hablando con dulzura y ligera timidez',
    'agitada': 'hablando ligeramente agitada y con respiración entrecortada',
    # Legacy English tags mapped cleanly to Spanish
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


def split_narration_dialogue(text: str) -> list[tuple[bool, str]]:
    """Split *whispered narration* and spoken dialogue into ordered segments."""
    raw_parts = re.split(r'(\*[^*]+\*)', text or '')
    segments: list[tuple[bool, str]] = []
    for part in raw_parts:
        s = part.strip()
        if not s:
            continue
        is_whisper = s.startswith('*') and s.endswith('*') and len(s) >= 2
        if is_whisper:
            s = s[1:-1].strip()
        else:
            s = s.strip('"\u201c\u201d\u00ab\u00bb').strip()
        s = re.sub(r'\*+', '', s).strip()
        if not s or not re.search(r'[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]', s):
            continue
        if segments and segments[-1][0] == is_whisper:
            segments[-1] = (is_whisper, f'{segments[-1][1]} {s}')
        else:
            segments.append((is_whisper, s))
    if len(segments) > 4:
        head = segments[:3]
        tail_is_whisper = segments[3][0]
        tail_text = ' '.join(seg[1] for seg in segments[3:])
        head.append((tail_is_whisper, tail_text))
        segments = head
    return segments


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


def _build_instruct(profile_instruct: str, req_instructions: Optional[str], cues: list[str], lang: str) -> str:
    parts = [profile_instruct]
    if req_instructions:
        parts.append(req_instructions.strip())
    if cues:
        prefix = 'Estilo al hablar: ' if lang == 'Spanish' else 'Delivery style: '
        parts.append(prefix + ', '.join(dict.fromkeys(cues)) + '.')
    return ' '.join(parts)


@app.post('/v1/audio/speech')
def synthesize(req: SpeechRequest):
    voice_key = (req.voice or 'shiro').strip().lower()
    if voice_key not in VOICE_PROFILES:
        voice_key = 'shiro'

    whisper_key = WHISPER_PAIR.get(voice_key)
    raw_input = req.input or ''

    if whisper_key and '*' in raw_input:
        segments = split_narration_dialogue(raw_input)
    else:
        segments = []

    if segments:
        chunks = []
        out_sr = 24000
        with _lock, torch.inference_mode():
            model = get_model()
            for is_whisper, seg_text in segments:
                seg_profile_key = whisper_key if is_whisper else voice_key
                seg_profile = VOICE_PROFILES[seg_profile_key]
                lang = resolve_language(req.language, seg_profile['language'])
                cleaned_seg, cues = extract_emotion_cues(seg_text, lang)
                if not cleaned_seg:
                    continue
                instruct = _build_instruct(seg_profile['instruct'], req.instructions, cues, lang)
                wavs, sr = model.generate_voice_design(
                    text=cleaned_seg,
                    language=lang,
                    instruct=instruct,
                    max_new_tokens=1024,
                )
                out_sr = sr
                if chunks:
                    chunks.append(np.zeros(int(sr * 0.22), dtype=np.float32))
                chunks.append(np.asarray(wavs[0], dtype=np.float32))

        if not chunks:
            raise HTTPException(status_code=400, detail='Empty input text')
        final_wav = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
    else:
        profile = VOICE_PROFILES[voice_key]
        lang = resolve_language(req.language, profile['language'])
        cleaned_text, cues = extract_emotion_cues(raw_input, lang)
        if not cleaned_text:
            raise HTTPException(status_code=400, detail='Empty input text')
        instruct = _build_instruct(profile['instruct'], req.instructions, cues, lang)
        with _lock, torch.inference_mode():
            model = get_model()
            wavs, out_sr = model.generate_voice_design(
                text=cleaned_text,
                language=lang,
                instruct=instruct,
                max_new_tokens=1024,
            )
        final_wav = wavs[0]

    buf = io.BytesIO()
    sf.write(buf, final_wav, out_sr, format='WAV')
    return Response(content=buf.getvalue(), media_type='audio/wav')


if __name__ == '__main__':
    port = int(os.environ.get('MODEL_PORT', '8000'))
    uvicorn.run(app, host='0.0.0.0', port=port, log_level='info')
