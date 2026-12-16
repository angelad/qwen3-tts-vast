import inspect
import io
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import traceback
from typing import Optional

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from faster_qwen3_tts import FasterQwen3TTS

MODEL_ID = os.environ.get('QWEN_TTS_MODEL', 'Qwen/Qwen3-TTS-12Hz-1.7B-Base')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(BASE_DIR, 'refs')
MANIFEST_PATH = os.path.join(REF_DIR, 'refs_manifest.json')
DEFAULT_SR = 24000

VOICE_PROFILES = {
    'stokie': {
        'language': 'Spanish',
        'ref': os.path.join(REF_DIR, 'stokie-es.wav'),
    },
    'stokie-es': {
        'language': 'Spanish',
        'ref': os.path.join(REF_DIR, 'stokie-es.wav'),
    },
    'stokie-whisper': {
        'language': 'Spanish',
        'ref': os.path.join(REF_DIR, 'stokie-whisper-es.wav'),
        'default_whisper': True,
    },
    'valeria': {
        'language': 'Spanish',
        'ref': os.path.join(REF_DIR, 'valeria-es.wav'),
    },
    'valeria-es': {
        'language': 'Spanish',
        'ref': os.path.join(REF_DIR, 'valeria-es.wav'),
    },
    'valeria-whisper': {
        'language': 'Spanish',
        'ref': os.path.join(REF_DIR, 'valeria-whisper-es.wav'),
        'default_whisper': True,
    },

    # Human reference voices (private testing, xvec_only=True)
    'shiro': {
        'language': 'Spanish',
        'ref': os.path.join(REF_DIR, 'shiro-es.wav'),
        'whisper_ref': os.path.join(REF_DIR, 'shiro-whisper-es.wav'),
    },
    'shiro-es': {
        'language': 'Spanish',
        'ref': os.path.join(REF_DIR, 'shiro-es.wav'),
        'whisper_ref': os.path.join(REF_DIR, 'shiro-whisper-es.wav'),
    },
    'shiro-whisper': {
        'language': 'Spanish',
        'ref': os.path.join(REF_DIR, 'shiro-whisper-es.wav'),
        'default_whisper': True,
    },
    'whisper': {
        'language': 'Spanish',
        'ref': os.path.join(REF_DIR, 'shiro-whisper-es.wav'),
        'default_whisper': True,
    },
    'orphie': {
        'language': 'Spanish',
        'ref': os.path.join(REF_DIR, 'orphie-es.wav'),
        'whisper_ref': os.path.join(REF_DIR, 'orphie-whisper-es.wav'),
    },
    'orphie-es': {
        'language': 'Spanish',
        'ref': os.path.join(REF_DIR, 'orphie-es.wav'),
        'whisper_ref': os.path.join(REF_DIR, 'orphie-whisper-es.wav'),
    },
    'orphie-whisper': {
        'language': 'Spanish',
        'ref': os.path.join(REF_DIR, 'orphie-whisper-es.wav'),
        'default_whisper': True,
    },
    'luna': {
        'language': 'Spanish',
        'ref': os.path.join(REF_DIR, 'luna-es.wav'),
        'whisper_ref': os.path.join(REF_DIR, 'luna-whisper-es.wav'),
    },
    'luna-es': {
        'language': 'Spanish',
        'ref': os.path.join(REF_DIR, 'luna-es.wav'),
        'whisper_ref': os.path.join(REF_DIR, 'luna-whisper-es.wav'),
    },
    'luna-whisper': {
        'language': 'Spanish',
        'ref': os.path.join(REF_DIR, 'luna-whisper-es.wav'),
        'default_whisper': True,
    },
    'sofia': {
        'language': 'Spanish',
        'ref': os.path.join(REF_DIR, 'sofia-es.wav'),
        'whisper_ref': os.path.join(REF_DIR, 'sofia-whisper-es.wav'),
    },
    'sofia-es': {
        'language': 'Spanish',
        'ref': os.path.join(REF_DIR, 'sofia-es.wav'),
        'whisper_ref': os.path.join(REF_DIR, 'sofia-whisper-es.wav'),
    },
    'sofia-whisper': {
        'language': 'Spanish',
        'ref': os.path.join(REF_DIR, 'sofia-whisper-es.wav'),
        'default_whisper': True,
    },
    'narrator': {
        'language': 'Spanish',
        'ref': os.path.join(REF_DIR, 'narrator-es.wav'),
    },
    'narrator-es': {
        'language': 'Spanish',
        'ref': os.path.join(REF_DIR, 'narrator-es.wav'),
    },

    # English voices
    'shiro-en': {
        'language': 'English',
        'ref': os.path.join(REF_DIR, 'shiro-en.wav'),
        'whisper_ref': os.path.join(REF_DIR, 'shiro-whisper-en.wav'),
    },
    'shiro-whisper-en': {
        'language': 'English',
        'ref': os.path.join(REF_DIR, 'shiro-whisper-en.wav'),
        'default_whisper': True,
    },
    'orphie-en': {
        'language': 'English',
        'ref': os.path.join(REF_DIR, 'orphie-en.wav'),
        'whisper_ref': os.path.join(REF_DIR, 'orphie-whisper-en.wav'),
    },
    'orphie-whisper-en': {
        'language': 'English',
        'ref': os.path.join(REF_DIR, 'orphie-whisper-en.wav'),
        'default_whisper': True,
    },
    'narrator-en': {
        'language': 'English',
        'ref': os.path.join(REF_DIR, 'narrator-en.wav'),
    },
}


def load_refs_manifest():
    if not os.path.exists(MANIFEST_PATH):
        return
    with open(MANIFEST_PATH, 'r', encoding='utf-8') as f:
        manifest = json.load(f)

    for base_name, info in manifest.items():
        clips = info.get('clips', {})
        # Cada efecto puede tener varias variantes ("files"); el worker elige una al azar.
        sfx_map = {
            k: [os.path.join(REF_DIR, f) for f in (v.get('files') or [v['file']])]
            for k, v in info.get('sfx', {}).items() if v.get('file')
        }
        lang = info.get('language') or 'Spanish'
        enriched = {'language': lang, 'sfx': sfx_map}

        normal = clips.get('normal')
        if normal:
            enriched['ref'] = os.path.join(REF_DIR, normal['file'])
            enriched['ref_text'] = normal['text']

        for state in ('whisper', 'playful', 'nervous', 'intense', 'surprised', 'shout', 'yielding', 'choked',
                      'complain', 'annoyed', 'worried', 'teary', 'excited', 'exercise', 'curious',
                      'seductive', 'sleepy', 'scared', 'scared_intense', 'firm'):
            clip = clips.get(state)
            if clip:
                enriched[f'{state}_ref'] = os.path.join(REF_DIR, clip['file'])
                enriched[f'{state}_text'] = clip['text']

        for alias in (base_name, f'{base_name}-es'):
            VOICE_PROFILES.setdefault(alias, {}).update(enriched)

        if 'whisper' in clips:
            w = clips['whisper']
            VOICE_PROFILES[f'{base_name}-whisper'] = {
                'language': lang,
                'ref': os.path.join(REF_DIR, w['file']),
                'ref_text': w['text'],
                'default_whisper': True,
                'sfx': sfx_map,
            }


load_refs_manifest()

VOICE_ALIASES = {
    'maria': 'valeria',
    'maria-narrated': 'valeria',
    'giulia': 'stokie',
    'javi': 'narrator',
    'sergio': 'narrator',
}

WHISPER_TAGS = {
    'susurro', 'susurrando', 'suave', 'tímida', 'timida',
    'whispering', 'whispers', 'soft',
}
PLAYFUL_TAGS = {
    'risita', 'ríe', 'rie', 'carcajada', 'coqueta', 'feliz',
    'giggles', 'laughs', 'chuckles', 'happy',
}
NERVOUS_TAGS = {
    'nerviosa', 'nervioso', 'temblando', 'suspira',
    'nervous', 'trembling', 'sighs',
}
# Estados de emoción de la tanda 5 (clave del manifest -> etiquetas).
COMPLAIN_TAGS = {'se queja', 'queja', 'quejándose', 'quejandose', 'protesta', 'berrinche', 'reclama', 'complains', 'whines'}
ANNOYED_TAGS = {'molesta', 'molesto', 'irritada', 'fastidiada', 'harta', 'sarcástica', 'sarcastica', 'cortante',
                'annoyed', 'irritated'}
WORRIED_TAGS = {'preocupada', 'preocupado', 'angustiada', 'inquieta', 'insegura', 'worried', 'anxious'}
TEARY_TAGS = {'llorosa', 'llorando', 'llora', 'triste', 'con lágrimas', 'al borde del llanto', 'voz quebrada',
              'crying', 'tearful', 'sad'}
EXCITED_TAGS = {'emocionada', 'emocionado', 'entusiasmada', 'eufórica', 'euforica', 'ilusionada', 'excited', 'thrilled'}
EXERCISE_TAGS = {'corriendo', 'sin aliento', 'agotada', 'exhausta', 'haciendo ejercicio', 'entrenando', 'ejercicio',
                 'running', 'out of breath', 'exhausted'}
CURIOUS_TAGS = {'intrigada', 'intrigado', 'curiosa', 'curioso', 'pregunta', 'curious', 'intrigued'}
SEDUCTIVE_TAGS = {'seductora', 'sensual', 'provocativa', 'insinuante', 'seductive', 'sultry'}
SLEEPY_TAGS = {'adormilada', 'somnolienta', 'soñolienta', 'medio dormida', 'dormida', 'sleepy', 'drowsy'}
SCARED_TAGS = {'asustada', 'asustado', 'con miedo', 'temerosa', 'miedo', 'scared', 'afraid'}
SCARED_INTENSE_TAGS = {'aterrada', 'aterrorizada', 'en pánico', 'pánico', 'panico', 'terror', 'terrified', 'panicking'}
FIRM_TAGS = {'firme', 'seria', 'serio', 'autoritaria', 'severa', 'ordena', 'firm', 'serious', 'stern'}
INTENSE_TAGS = {
    'gime', 'gemido', 'gemidos', 'jadea', 'jadeo', 'jadeando', 'agitada', 'suplica',
    'moans', 'moaning', 'gasps', 'panting',
}
SURPRISED_TAGS = {
    'sorprendida', 'surprised',
}
SHOUT_TAGS = {
    'grita', 'grito', 'gritando', 'enojada', 'enojado', 'furiosa',
    'shouting', 'screaming', 'yelling', 'angry',
}

YIELDING_TAGS = {
    'cediendo', 'cede', 'apenada', 'avergonzada', 'entrecortada', 'tímida y nerviosa', 'timida y nerviosa',
    'yielding', 'embarrassed',
}
CHOKED_TAGS = {
    'sin aire', 'ahogada', 'asfixiada', 'atragantada', 'contenida', 'estrangulada', 'sin aliento',
    'choked', 'choking', 'breathless',
}

SFX_GIGGLE_TAGS = {'risita', 'ríe', 'rie', 'giggles', 'chuckles'}
SFX_SIGH_TAGS = {'suspira', 'sighs'}
SFX_GASP_TAGS = {'sorprendida', 'surprised'}
SFX_PANT_TAGS = {'jadea', 'jadeo', 'jadeando', 'agitada', 'panting', 'gasps'}
SFX_MOAN_TAGS = {'gime', 'gemido', 'gemidos', 'suplica', 'moans', 'moaning'}

# Efectos ampliados (clave del manifest -> etiquetas). Se comprueban antes que los básicos.
SFX_EXTRA_TAGS: dict[str, set[str]] = {
    'moan_long': {'gemido largo', 'gime largo', 'long moan'},
    'moan_intense': {'gime fuerte', 'gemido intenso', 'gemidos intensos', 'gime intensamente', 'moans loudly'},
    'ah_rising': {'ah ascendente', 'gemido ascendente'},
    'ah_shout': {'grita de placer', 'grito de placer', 'gemido gritado', 'cries out'},
    'ah_continuous': {'gime sin parar', 'gemidos continuos', 'gime sin control', 'moaning nonstop'},
    'ah_pain': {'gime de dolor', 'gemido de dolor', 'gemido adolorido', 'adolorida', 'quejido'},
    'climax': {'orgasmo', 'clímax', 'climax', 'llega al orgasmo', 'se corre', 'orgasm'},
    'pant_intense': {'jadea fuerte', 'jadeo intenso', 'jadea sin aliento', 'pants hard'},
    'gasp_soft': {'sobresalto leve', 'sobresalto suave', 'soft gasp'},
    'gasp_strong': {'sobresalto', 'se sobresalta', 'sharp gasp'},
    'gasp_long': {'sobresalto largo', 'long gasp'},
    'yes': {'sí', 'si', 'dice sí'},
    'yes_multi': {'sí sí', 'si si', 'sí, sí', 'sí sí sí', 'repite sí'},
    'whimper': {'gimotea', 'gimoteo', 'se contiene', 'ahoga un gemido', 'gemido ahogado', 'whimpers'},
    'hesitate': {'duda', 'dudando', 'titubea', 'vacila', 'hesitates'},
    'umm': {'umm', 'mmm', 'hums'},
    # Tanda 5
    'hmph_complain': {'hmph queja', 'bufa', 'bufido', 'berrinche hmph', 'huffs indignantly'},
    'hmph': {'hmph', 'resoplido molesto', 'gruñe', 'gruñido', 'scoffs'},
    'hmm': {'hmm', 'pensativa', 'pensando', 'reflexiona', 'medita', 'ponders'},
    'sob': {'solloza', 'sollozo', 'sollozando', 'gimotea llorando', 'sorbe la nariz', 'sobs', 'sniffles'},
    'huff': {'resopla', 'resoplido', 'resopla cansada', 'jadea cansada', 'huffs', 'puffs'},
    'laugh': {'carcajada', 'se carcajea', 'ríe fuerte', 'rie fuerte', 'risa fuerte', 'laughs', 'laughs loudly'},
    'yawn': {'bosteza', 'bostezo', 'bostezando', 'yawns'},
    'kiss_peck': {'besito', 'da un besito', 'beso corto', 'mua', 'pecks', 'kisses'},
    'gulp': {'traga saliva', 'tragando saliva', 'traga', 'gulps', 'swallows'},
    'tsk': {'tsk', 'chasquea la lengua', 'chasquido', 'chasquea', 'clicks tongue', 'tuts'},
}
# Para voces sin el efecto ampliado (p. ej. valeria): usar el básico más parecido.
SFX_FALLBACK = {
    'moan_long': 'moan', 'moan_intense': 'moan', 'ah_rising': 'moan', 'ah_shout': 'moan',
    'ah_continuous': 'moan', 'ah_pain': 'moan', 'climax': 'moan', 'whimper': 'moan',
    'pant_intense': 'pant', 'gasp_soft': 'gasp', 'gasp_strong': 'gasp', 'gasp_long': 'gasp',
    'laugh': 'giggle', 'sob': 'sigh', 'huff': 'pant', 'hmph_complain': 'sigh', 'yawn': 'sigh',
}
# Interjección inicial que el efecto ya "dice": se quita del texto hablado.
_MOANISH_RE = r'^(?:[¡!¿]*\b(?:a+h+n*|m+m+h*|h+m+n*|n+g?h+|o+h+|h+a+h*)\b[-,\s.…!¡?]*)+'
SFX_STRIP_PATTERNS = {
    'giggle': r'^(?:(?:j[aei]j[aei]+|h[ae]h[ae]+|k[ae]k[ae]+)[,\s.…!¡?¿]*)+',
    'sigh': r'^(?:(?:ay+|ah+)[,\s.…!¡]*)+',
    'yes': r'^(?:[¡!¿]*\bs[ií]+\b[,\s.…!¡?]*)+',
    'yes_multi': r'^(?:[¡!¿]*\bs[ií]+\b[,\s.…!¡?]*)+',
    'hesitate': r'^(?:[¡!¿]*\b(?:[ea]-[ea]h*|eh+|ah+)\b[-,\s.…!¡?]*)+',
    'umm': r'^(?:\b(?:u+m+|m+|e+m+|h+m+)\b[,\s.…]*)+',
    'hmph': r'^(?:[¡!¿]*\b(?:h+m+p*h*|m+h+|p+f+|b+u+f+)\b[,\s.…!?]*)+',
    'hmph_complain': r'^(?:[¡!¿]*\b(?:h+m+p*h*|m+h+|p+f+|b+u+f+)\b[,\s.…!?]*)+',
    'hmm': r'^(?:[¿]*\b(?:h+m+|m+h*|e+m+)\b[,\s.…?]*)+',
    'sob': r'^(?:\b(?:sni+f+|snf+|hic|bua+h*|ay+)\b[,\s.…]*)+',
    'huff': r'^(?:[¡!]*\b(?:u+f+|f+u+h*|pu+f+|ha+h+)\b[,\s.…!]*)+',
    'laugh': r'^(?:(?:[aj]*j[aei]j[aei]+|h[ae]h[ae]+)[,\s.…!?]*)+',
    'yawn': r'^(?:\b(?:a+h*u*m+|ha+u*m+|a+h+)\b[,\s.…]*)+',
    'kiss_peck': r'^(?:[¡!]*\b(?:mu+a+k?|mwah?|chu+)\b[,\s.…!]*)+',
    'gulp': r'^(?:\b(?:glup|gulp|glu+p)\b[,\s.…]*)+',
    'tsk': r'^(?:[¡!]*\b(?:ts+k*|tch+|ch+s+t*)\b[,\s.…!]*)+',
}
SPEECH_CHARS_RE = re.compile(r'[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]')

# Las etiquetas de efectos ampliados también eligen la voz con la que se dice el resto de la frase.
_EXTRA_INTENSE_KEYS = ('moan_long', 'moan_intense', 'ah_rising', 'ah_shout', 'ah_continuous', 'ah_pain',
                       'climax', 'pant_intense', 'whimper', 'yes', 'yes_multi')
INTENSE_TAGS = INTENSE_TAGS | {t for k in _EXTRA_INTENSE_KEYS for t in SFX_EXTRA_TAGS[k]}
SURPRISED_TAGS = SURPRISED_TAGS | SFX_EXTRA_TAGS['gasp_soft'] | SFX_EXTRA_TAGS['gasp_strong'] | SFX_EXTRA_TAGS['gasp_long']
YIELDING_TAGS = YIELDING_TAGS | SFX_EXTRA_TAGS['hesitate'] | SFX_EXTRA_TAGS['umm']
COMPLAIN_TAGS = COMPLAIN_TAGS | SFX_EXTRA_TAGS['hmph_complain']
ANNOYED_TAGS = ANNOYED_TAGS | SFX_EXTRA_TAGS['hmph'] | SFX_EXTRA_TAGS['tsk']
CURIOUS_TAGS = CURIOUS_TAGS | SFX_EXTRA_TAGS['hmm']
TEARY_TAGS = TEARY_TAGS | SFX_EXTRA_TAGS['sob']
EXERCISE_TAGS = EXERCISE_TAGS | SFX_EXTRA_TAGS['huff']
PLAYFUL_TAGS = PLAYFUL_TAGS | SFX_EXTRA_TAGS['laugh']
SLEEPY_TAGS = SLEEPY_TAGS | SFX_EXTRA_TAGS['yawn']
NERVOUS_TAGS = NERVOUS_TAGS | SFX_EXTRA_TAGS['gulp']

# Prioridad de voces (la primera cuyo estado exista y cuya etiqueta aparezca gana): (estado, etiquetas, temperatura)
STATE_ROUTES: list[tuple[str, set, float]] = [
    ('choked', CHOKED_TAGS, 0.74),
    ('intense', INTENSE_TAGS, 0.76),
    ('yielding', YIELDING_TAGS, 0.72),
    ('scared_intense', SCARED_INTENSE_TAGS, 0.77),
    ('teary', TEARY_TAGS, 0.74),
    ('scared', SCARED_TAGS, 0.74),
    ('complain', COMPLAIN_TAGS, 0.76),
    ('surprised', SURPRISED_TAGS, 0.76),
    ('shout', SHOUT_TAGS, 0.76),
    ('annoyed', ANNOYED_TAGS, 0.74),
    ('worried', WORRIED_TAGS, 0.73),
    ('exercise', EXERCISE_TAGS, 0.74),
    ('excited', EXCITED_TAGS, 0.76),
    ('seductive', SEDUCTIVE_TAGS, 0.74),
    ('playful', PLAYFUL_TAGS, 0.75),
    ('curious', CURIOUS_TAGS, 0.74),
    ('sleepy', SLEEPY_TAGS, 0.70),
    ('firm', FIRM_TAGS, 0.72),
    ('nervous', NERVOUS_TAGS, 0.72),
]

SPANISH_HINTS = re.compile(
    r'[áéíóúüñ¿¡]|\b(que|de|el|la|los|las|un|una|por|para|con|como|pero|más|sí|no|está|estoy|eres|tengo|quiero|hola|buenas|perdón|espera|contigo|conmigo)\b',
    re.IGNORECASE,
)

app = FastAPI(title='Faster-Qwen3-TTS 1.7B-Base Worker')
_lock = threading.Lock()
_model = None
_clone_sig_params = set()
_sfx_cache: dict[str, tuple[np.ndarray, int]] = {}


def get_model():
    global _model, _clone_sig_params
    if _model is None:
        has_cuda = torch.cuda.is_available()
        device = 'cuda:0' if has_cuda else 'cpu'
        if has_cuda and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        elif has_cuda:
            dtype = torch.float16
        else:
            dtype = torch.float32

        fp_sig = set(inspect.signature(FasterQwen3TTS.from_pretrained).parameters.keys())
        fp_kwargs = {}
        if 'device' in fp_sig:
            fp_kwargs['device'] = device
        elif 'device_map' in fp_sig:
            fp_kwargs['device_map'] = device
        if 'dtype' in fp_sig:
            fp_kwargs['dtype'] = dtype
        elif 'torch_dtype' in fp_sig:
            fp_kwargs['torch_dtype'] = dtype
        if 'backend' in fp_sig and has_cuda:
            fp_kwargs['backend'] = 'torch'

        _model = FasterQwen3TTS.from_pretrained(MODEL_ID, **fp_kwargs)
        _clone_sig_params = set(inspect.signature(_model.generate_voice_clone).parameters.keys())
        print(f'Loaded {MODEL_ID} on {device} ({dtype}), clone_params={sorted(_clone_sig_params)}', flush=True)
    return _model


def detect_language(text: str, default_lang: str, explicit_lang: Optional[str]) -> str:
    if explicit_lang:
        low = explicit_lang.strip().lower()
        if low in ('spanish', 'es', 'español'):
            return 'Spanish'
        if low in ('english', 'en', 'inglés'):
            return 'English'
    if SPANISH_HINTS.search(text or ''):
        return 'Spanish'
    return default_lang


FX_MARK_RE = re.compile(r'\[fx:([a-z_.+]{1,40})\]')


def split_narration_dialogue(text: str) -> list[tuple[bool, str]]:
    """Split *narration* and spoken dialogue into ordered segments."""
    raw_parts = re.split(r'(\*[^*]+\*)', text or '')
    segments: list[tuple[bool, str]] = []
    for part in raw_parts:
        s = part.strip()
        if not s:
            continue
        is_narration = s.startswith('*') and s.endswith('*') and len(s) >= 2
        if is_narration:
            s = s[1:-1].strip()
        else:
            s = s.strip('"\u201c\u201d\u00ab\u00bb').strip()
        s = re.sub(r'\*+', '', s).strip()
        if not s or not re.search(r'[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]', s):
            continue
        if segments and segments[-1][0] == is_narration:
            segments[-1] = (is_narration, f'{segments[-1][1]} {s}')
        else:
            segments.append((is_narration, s))
    if len(segments) > 8:
        head = segments[:7]
        tail_is_narration = segments[7][0]
        tail_text = ' '.join(seg[1] for seg in segments[7:])
        head.append((tail_is_narration, tail_text))
        segments = head
    return segments


def extract_tags(text: str) -> tuple[str, list[str]]:
    tags: list[str] = []

    def _repl(match):
        tag = match.group(1).strip().lower()
        if tag:
            tags.append(tag)
        return ''

    cleaned = re.sub(r'\[([^\]]{1,40})\]', _repl, text or '')
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned, tags


def chunk_long_text(text: str, max_chars: int = 220) -> list[str]:
    text = re.sub(r'\s+', ' ', text or '').strip()
    if len(text) <= max_chars:
        return [text] if text else []
    sentences = re.split(r'(?<=[.!?…])\s+', text)
    chunks: list[str] = []
    cur = ''
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ''
            words = sent.split(' ')
            sub = ''
            for w in words:
                if len(sub) + len(w) + 1 > max_chars and sub:
                    chunks.append(sub)
                    sub = w
                else:
                    sub = f'{sub} {w}'.strip()
            if sub:
                chunks.append(sub)
        elif len(cur) + len(sent) + 1 > max_chars and cur:
            chunks.append(cur)
            cur = sent
        else:
            cur = f'{cur} {sent}'.strip()
    if cur:
        chunks.append(cur)
    return chunks


def _fade_edges(wav: np.ndarray, sr: int = DEFAULT_SR, ms: float = 10.0) -> np.ndarray:
    n = min(int(sr * ms / 1000.0), len(wav) // 4)
    if n <= 1:
        return wav
    out = wav.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def apply_soft_thought_fx(wav: np.ndarray, sr: int = DEFAULT_SR) -> np.ndarray:
    """Ultra-light close-mic warmth for *narration* preserving natural vocal clarity."""
    if len(wav) == 0:
        return wav.astype(np.float32)
    x = wav.astype(np.float32) - float(np.mean(wav))
    n = len(x)
    freqs = np.fft.rfftfreq(n, 1.0 / float(sr))
    spec = np.fft.rfft(x)
    h_shelf = 1.0 / np.sqrt(1.0 + (freqs / 9000.0) ** 2)
    h_warmth = 1.0 / np.sqrt(1.0 + (freqs / 240.0) ** 4)
    h_total = (0.86 + 0.14 * h_shelf + 0.05 * h_warmth).astype(np.float32)
    y = np.fft.irfft(spec * h_total, n=n).astype(np.float32)
    y = y - float(np.mean(y))
    rms = float(np.sqrt(np.mean(y * y)))
    if rms > 1e-6:
        gain = min(0.078 / rms, 0.78 / max(float(np.max(np.abs(y))), 1e-6))
        y = y * gain
    peak = float(np.max(np.abs(y)))
    if peak > 0.78:
        y = y * (0.78 / peak)
    return _fade_edges(y, sr, ms=10.0)


def normalize_dialogue_audio(wav: np.ndarray, sr: int = DEFAULT_SR) -> np.ndarray:
    if len(wav) == 0:
        return wav.astype(np.float32)
    y = wav.astype(np.float32) - float(np.mean(wav))
    rms = float(np.sqrt(np.mean(y * y)))
    if rms > 1e-6:
        gain = min(0.105 / rms, 0.92 / max(float(np.max(np.abs(y))), 1e-6))
        y = y * gain
    peak = float(np.max(np.abs(y)))
    if peak > 0.92:
        y = y * (0.92 / peak)
    return _fade_edges(y, sr, ms=10.0)


def select_ref_and_mode(
    profile: dict,
    is_narration: bool,
    tags: list[str],
    clone_mode: str,
) -> tuple[str, Optional[str], bool, bool, float]:
    """Return (ref_audio, ref_text, use_xvec_only, use_soft_fx, temperature)."""
    mode = (clone_mode or 'auto').strip().lower()
    primary_ref = profile['ref']
    primary_text = profile.get('ref_text')

    # Narration: use clean ICL when verified transcript exists (avoids xvec robotic flatness)
    if is_narration:
        if mode != 'xvec' and primary_text:
            return primary_ref, primary_text, False, True, 0.72
        return primary_ref, None, True, True, 0.70

    if profile.get('default_whisper'):
        w_text = profile.get('ref_text')
        use_xvec = (mode == 'xvec') or not w_text
        return primary_ref, (None if use_xvec else w_text), use_xvec, True, 0.70

    if mode == 'xvec':
        use_soft = any(t in WHISPER_TAGS for t in tags)
        return primary_ref, None, True, use_soft, (0.70 if use_soft else 0.72)

    # 7-state emotional routing (verified clean ICL clips; neutral dialogue also uses clean ICL when available)
    chosen_ref = primary_ref
    chosen_text = primary_text
    use_soft = False
    temp = 0.72

    route = next(
        (r for r in STATE_ROUTES if profile.get(f'{r[0]}_ref') and any(t in r[1] for t in tags)),
        None,
    )
    if route:
        state, _tags, temp = route
        chosen_ref = profile[f'{state}_ref']
        chosen_text = profile.get(f'{state}_text')
    elif any(t in WHISPER_TAGS for t in tags):
        if profile.get('whisper_ref'):
            chosen_ref = profile['whisper_ref']
            chosen_text = profile.get('whisper_text')
        use_soft = True
        temp = 0.70
    else:
        if primary_text:
            return primary_ref, primary_text, False, False, 0.72
        return primary_ref, None, True, False, 0.72

    use_xvec = not chosen_text
    return chosen_ref, (None if use_xvec else chosen_text), use_xvec, use_soft, temp


def _pick_sfx(sfx_map: dict, key: str) -> Optional[str]:
    files = sfx_map.get(key)
    if not files:
        return None
    if isinstance(files, str):
        return files
    return random.choice(files)


def select_sfx(profile: dict, tags: list[str]) -> tuple[Optional[str], Optional[str]]:
    sfx_map = profile.get('sfx') or {}
    if not sfx_map or not tags:
        return None, None
    for tag in tags:
        for key, key_tags in SFX_EXTRA_TAGS.items():
            if tag in key_tags:
                path = _pick_sfx(sfx_map, key)
                if path:
                    return key, path
                fb = SFX_FALLBACK.get(key)
                if fb and _pick_sfx(sfx_map, fb):
                    return fb, _pick_sfx(sfx_map, fb)
        if tag in SFX_GIGGLE_TAGS and sfx_map.get('giggle'):
            return 'giggle', _pick_sfx(sfx_map, 'giggle')
        if tag in SFX_PANT_TAGS:
            if sfx_map.get('pant'):
                return 'pant', _pick_sfx(sfx_map, 'pant')
            if sfx_map.get('moan'):
                return 'moan', _pick_sfx(sfx_map, 'moan')
        if tag in SFX_GASP_TAGS and sfx_map.get('gasp'):
            return 'gasp', _pick_sfx(sfx_map, 'gasp')
        if tag in SFX_MOAN_TAGS and sfx_map.get('moan'):
            return 'moan', _pick_sfx(sfx_map, 'moan')
        if tag in SFX_SIGH_TAGS and sfx_map.get('sigh'):
            return 'sigh', _pick_sfx(sfx_map, 'sigh')
    return None, None


def strip_sfx_interjection(sfx_key: Optional[str], text: str) -> str:
    """Quita la interjección inicial que el efecto ya representa. Puede devolver '' (sólo efecto)."""
    if not sfx_key:
        return text
    pattern = SFX_STRIP_PATTERNS.get(sfx_key, _MOANISH_RE)
    stripped = re.sub(pattern, '', text, flags=re.IGNORECASE).strip()
    if not SPEECH_CHARS_RE.search(stripped):
        return ''
    return stripped


def load_and_scale_sfx(sfx_path: str, target_rms: float, target_sr: int) -> Optional[np.ndarray]:
    if not sfx_path or not os.path.exists(sfx_path):
        return None
    cached = _sfx_cache.get(sfx_path)
    if cached is None:
        wav, sr = sf.read(sfx_path, dtype='float32', always_2d=False)
        if wav.ndim > 1:
            wav = np.mean(wav, axis=1)
        wav = wav.astype(np.float32)
        _sfx_cache[sfx_path] = (wav, int(sr))
    else:
        wav, sr = cached

    if len(wav) == 0:
        return None
    if sr != target_sr:
        n_out = int(round(len(wav) * float(target_sr) / float(sr)))
        x_old = np.linspace(0.0, 1.0, num=len(wav), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=max(1, n_out), endpoint=False)
        wav = np.interp(x_new, x_old, wav).astype(np.float32)
    else:
        wav = wav.copy()

    wav = wav - float(np.mean(wav))
    rms = float(np.sqrt(np.mean(wav * wav)))
    if rms > 1e-6:
        desired_rms = max(0.03, target_rms * 0.85)
        gain = min(desired_rms / rms, 0.82 / max(float(np.max(np.abs(wav))), 1e-6))
        wav = wav * gain
    return _fade_edges(wav, target_sr, ms=15.0)


def _to_numpy_wav(out) -> tuple[np.ndarray, int]:
    sr = DEFAULT_SR
    audio = out
    if isinstance(out, tuple) and len(out) == 2:
        audio, sr_val = out
        if sr_val:
            sr = int(sr_val)
    if isinstance(audio, (list, tuple)):
        if not audio:
            return np.zeros(0, dtype=np.float32), sr
        audio = audio[0]
    if torch.is_tensor(audio):
        audio = audio.detach().cpu().float().numpy()
    else:
        audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1 if audio.shape[-1] <= 4 else 0)
    return np.squeeze(audio).astype(np.float32), sr


def synthesize_chunk(
    text: str,
    language: str,
    ref_audio: str,
    ref_text: Optional[str],
    xvec_only: bool,
    temperature: float,
) -> tuple[np.ndarray, int]:
    model = get_model()
    kwargs = {
        'text': text,
        'language': language,
        'ref_audio': ref_audio,
    }
    if 'ref_text' in _clone_sig_params:
        kwargs['ref_text'] = '' if (xvec_only or not ref_text) else ref_text
    if 'xvec_only' in _clone_sig_params:
        kwargs['xvec_only'] = bool(xvec_only)
    elif 'x_vector_only_mode' in _clone_sig_params:
        kwargs['x_vector_only_mode'] = bool(xvec_only)
    if 'temperature' in _clone_sig_params:
        kwargs['temperature'] = float(temperature)
    if 'top_p' in _clone_sig_params:
        kwargs['top_p'] = 0.88
    if 'repetition_penalty' in _clone_sig_params:
        kwargs['repetition_penalty'] = 1.10
    elif 'repeat_penalty' in _clone_sig_params:
        kwargs['repeat_penalty'] = 1.10

    max_tok = min(360, max(64, int(len(text) * 2.2) + 28))
    if 'max_new_tokens' in _clone_sig_params:
        kwargs['max_new_tokens'] = max_tok
    elif 'max_tokens' in _clone_sig_params:
        kwargs['max_tokens'] = max_tok

    out = model.generate_voice_clone(**kwargs)
    return _to_numpy_wav(out)


def encode_audio(wav: np.ndarray, sr: int, fmt: str) -> tuple[bytes, str]:
    target_fmt = (fmt or 'wav').strip().lower()
    buf = io.BytesIO()
    sf.write(buf, wav, sr, subtype='PCM_16', format='WAV')
    wav_bytes = buf.getvalue()
    if target_fmt != 'ogg':
        return wav_bytes, 'audio/wav'

    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f_in:
        f_in.write(wav_bytes)
        in_path = f_in.name
    out_path = in_path[:-4] + '.ogg'
    try:
        subprocess.run(
            ['ffmpeg', '-y', '-i', in_path, '-c:a', 'libopus', '-b:a', '48k', '-vbr', 'on', out_path],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with open(out_path, 'rb') as f_out:
            return f_out.read(), 'audio/ogg'
    finally:
        for p in (in_path, out_path):
            try:
                if os.path.exists(p):
                    os.unlink(p)
            except OSError:
                pass


class SpeechSegment(BaseModel):
    text: str
    voice: Optional[str] = None
    # Sólo marca el tramo como narración (para el ambiente del plugin); la voz se sintetiza normal.
    narration: Optional[bool] = None


class SpeechRequest(BaseModel):
    input: Optional[str] = ''
    voice: str = 'stokie'
    # Varias voces en una sola petición: [{text, voice, narration?}] -> un único WAV unido, en orden.
    segments: Optional[list[SpeechSegment]] = None
    language: Optional[str] = None
    clone_mode: Optional[str] = 'auto'
    speed: Optional[float] = 1.0
    response_format: Optional[str] = 'wav'


@app.on_event('startup')
def warmup():
    try:
        with _lock:
            model = get_model()
            if hasattr(model, 'warmup'):
                try:
                    model.warmup(prefill_len=100)
                    print('CUDA graph prefill warmup complete', flush=True)
                except Exception as exc:
                    print(f'model.warmup skipped: {exc}', flush=True)

            stokie = VOICE_PROFILES['stokie']
            wav1, sr1 = synthesize_chunk(
                text='Hola.',
                language='Spanish',
                ref_audio=stokie['ref'],
                ref_text=None,
                xvec_only=True,
                temperature=0.72,
            )
            wav2, sr2 = synthesize_chunk(
                text='Espera.',
                language='Spanish',
                ref_audio=stokie['intense_ref'],
                ref_text=stokie['intense_text'],
                xvec_only=False,
                temperature=0.76,
            )
            if len(wav1) == 0 or len(wav2) == 0:
                raise RuntimeError('Warmup synthesis returned empty audio')
            print(f'Qwen3-TTS ready (model={MODEL_ID}, xvec_samples={len(wav1)}@{sr1}, icl_samples={len(wav2)}@{sr2})', flush=True)
    except Exception:
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        raise


@app.get('/health')
def health():
    return {
        'ok': True,
        'model': MODEL_ID,
        'engine': 'faster-qwen3-tts-1.7b-base',
        'voices': sorted(VOICE_PROFILES.keys()),
    }


MAX_REQUEST_SEGMENTS = 24


def resolve_profile(voice: Optional[str]) -> tuple[str, dict]:
    key = (voice or 'stokie').strip().lower()
    key = VOICE_ALIASES.get(key, key)
    if key not in VOICE_PROFILES:
        key = 'stokie'
    profile = VOICE_PROFILES[key]
    if not os.path.exists(profile['ref']):
        raise HTTPException(status_code=500, detail=f"Missing reference audio: {profile['ref']}")
    return key, profile


def parse_text_parts(raw_input: str) -> list[tuple[bool, str]]:
    raw_input = raw_input or ''
    if '*' in raw_input:
        return split_narration_dialogue(raw_input)
    return [(False, raw_input.strip('"\u201c\u201d\u00ab\u00bb').strip())]


def build_jobs(req: 'SpeechRequest') -> list[tuple[str, dict, bool, bool, str]]:
    """Lista ordenada de (voz, perfil, marca_narraci\u00f3n, sintetizar_como_narraci\u00f3n, texto)."""
    jobs: list[tuple[str, dict, bool, bool, str]] = []
    if req.segments:
        if len(req.segments) > MAX_REQUEST_SEGMENTS:
            raise HTTPException(status_code=400, detail=f'Too many segments (max {MAX_REQUEST_SEGMENTS})')
        for seg in req.segments:
            key, profile = resolve_profile(seg.voice or req.voice)
            for is_narr, text in parse_text_parts(seg.text):
                if not text:
                    continue
                if seg.narration is None:
                    jobs.append((key, profile, is_narr, is_narr, text))
                else:
                    # Voz de narrador expl\u00edcita: se oye con su voz normal, sin el filtro de pensamiento.
                    jobs.append((key, profile, bool(seg.narration), False, text))
        return jobs
    key, profile = resolve_profile(req.voice)
    return [(key, profile, n, n, t) for n, t in parse_text_parts(req.input or '')]


@app.post('/v1/audio/speech')
def synthesize(req: SpeechRequest):
    jobs = build_jobs(req)

    chunks: list[np.ndarray] = []
    out_sr = DEFAULT_SR
    prev_is_narration: Optional[bool] = None
    prev_voice: Optional[str] = None
    # Tramos (muestra inicial, final, narración?, texto) para que el plugin ponga ambiente sólo en la narración.
    seg_marks: list[dict] = []

    def _mark(wav_part: np.ndarray, narr: bool, txt: str, fx_points: Optional[list] = None):
        start = sum(len(c) for c in chunks) - len(wav_part)
        m = {'s': int(start), 'e': int(start + len(wav_part)), 'n': bool(narr), 't': (txt or '')[:600]}
        if fx_points:
            m['fx'] = [{'at': int(start + off), 'k': k} for off, k in fx_points]
        seg_marks.append(m)

    def _pause() -> float:
        if prev_voice is not None and prev_voice != voice_key:
            return 0.30
        return 0.24 if (prev_is_narration is not None and prev_is_narration != is_narration) else 0.14

    with _lock:
        for voice_key, profile, is_narration, synth_narration, seg_text in jobs:
            # Marcas [fx:...] del plugin: puntos de la narración donde se insertará un efecto de sonido.
            fx_pieces = [(seg_text, None)]
            if is_narration and '[fx:' in seg_text:
                parts = FX_MARK_RE.split(seg_text)
                fx_pieces = [(parts[i], parts[i + 1] if i + 1 < len(parts) else None) for i in range(0, len(parts), 2)]
            seg_text = FX_MARK_RE.sub(' ', seg_text)
            cleaned_seg, tags = extract_tags(seg_text)
            sfx_key, sfx_path = (None, None) if is_narration else select_sfx(profile, tags)
            if sfx_key:
                cleaned_seg = strip_sfx_interjection(sfx_key, cleaned_seg)

            # Segmento sólo con efecto (p. ej. "[orgasmo] Aaah..."): se reproduce el efecto sin voz.
            if not SPEECH_CHARS_RE.search(cleaned_seg or ''):
                if not sfx_path:
                    continue
                sfx_only = load_and_scale_sfx(sfx_path, 0.105, out_sr)
                if sfx_only is None or len(sfx_only) == 0:
                    continue
                if chunks:
                    chunks.append(np.zeros(int(out_sr * _pause()), dtype=np.float32))
                chunks.append(sfx_only)
                _mark(sfx_only, is_narration, seg_text)
                prev_is_narration = is_narration
                prev_voice = voice_key
                continue

            ref_audio, ref_text, use_xvec, use_soft_fx, temp = select_ref_and_mode(
                profile=profile,
                is_narration=synth_narration,
                tags=tags,
                clone_mode=req.clone_mode or 'auto',
            )
            if not os.path.exists(ref_audio):
                ref_audio = profile['ref']
                ref_text = None
                use_xvec = True

            lang = detect_language(cleaned_seg, profile['language'], req.language)
            sub_parts: list[np.ndarray] = []
            fx_points: list = []
            for piece_text, fx_key in fx_pieces:
                piece_clean = extract_tags(piece_text)[0] if len(fx_pieces) > 1 else cleaned_seg
                for sub_text in chunk_long_text(piece_clean, max_chars=220):
                    part_wav, sr = synthesize_chunk(
                        text=sub_text,
                        language=lang,
                        ref_audio=ref_audio,
                        ref_text=ref_text,
                        xvec_only=use_xvec,
                        temperature=temp,
                    )
                    if len(part_wav) > 0:
                        out_sr = sr
                        sub_parts.append(part_wav)
                if fx_key:
                    fx_points.append((sum(len(p) for p in sub_parts), fx_key))

            if not sub_parts:
                continue

            seg_wav = sub_parts[0] if len(sub_parts) == 1 else np.concatenate(sub_parts)
            if use_soft_fx:
                seg_wav = apply_soft_thought_fx(seg_wav, out_sr)
            else:
                seg_wav = normalize_dialogue_audio(seg_wav, out_sr)

            if not is_narration and sfx_path:
                seg_rms = float(np.sqrt(np.mean(seg_wav * seg_wav))) if len(seg_wav) else 0.105
                sfx_wav = load_and_scale_sfx(sfx_path, seg_rms, out_sr)
                if sfx_wav is not None and len(sfx_wav) > 0:
                    breath_gap = np.zeros(int(out_sr * 0.07), dtype=np.float32)
                    seg_wav = np.concatenate([sfx_wav, breath_gap, seg_wav])

            if chunks:
                chunks.append(np.zeros(int(out_sr * _pause()), dtype=np.float32))
            chunks.append(seg_wav)
            _mark(seg_wav, is_narration, seg_text, fx_points)
            prev_is_narration = is_narration
            prev_voice = voice_key

    if not chunks:
        raise HTTPException(status_code=400, detail='Empty audio synthesis')

    final_wav = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
    payload_bytes, media_type = encode_audio(final_wav, out_sr, req.response_format or 'wav')
    if media_type == 'audio/wav':
        payload_bytes = append_segments_chunk(payload_bytes, seg_marks, out_sr)
    return Response(content=payload_bytes, media_type=media_type)


def append_segments_chunk(wav_bytes: bytes, marks: list, sr: int) -> bytes:
    """Añade al WAV un chunk RIFF 'tseg' con JSON de los tramos. Los reproductores lo ignoran."""
    try:
        import json as _json
        import struct
        body = _json.dumps({'sr': sr, 'segs': marks}, ensure_ascii=False).encode('utf-8')
        if len(body) % 2:
            body += b' '
        out = bytearray(wav_bytes) + b'tseg' + struct.pack('<I', len(body)) + body
        struct.pack_into('<I', out, 4, len(out) - 8)
        return bytes(out)
    except Exception as exc:
        print(f'tseg chunk skipped: {exc}', flush=True)
        return wav_bytes


if __name__ == '__main__':
    port = int(os.environ.get('MODEL_PORT', '8000'))
    uvicorn.run(app, host='0.0.0.0', port=port, log_level='info')
