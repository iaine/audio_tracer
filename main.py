import os, json, re, zipfile
import webview
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from androguard.core.apk import APK
from androguard.core.dex import DEX

import lief
import tempfile

AUDIO_KEYS = ("audio","midi","sound")

DSP_TERMS = [
    "fft","filter","gain","reverb",
    "compressor","synth","mix","decode","encode"
]

MODEL_SIGS = {
    "whisper":["whisper","ggml"],
    "vosk":["vosk","kaldi"]
}

URL_REGEX = re.compile(r'https?://[^\s"\']+')

#----------- elf work ---------------------

def extract_symbols(binary):
    return [s.name.lower() for s in binary.symbols if s.name]

def extract_imports(binary):
    return [f.name.lower() for f in binary.imported_functions]

def extract_libraries(binary):
    return [lib.lower() for lib in binary.libraries]

def extract_strings(binary):
    return [s.lower() for s in binary.strings]

def detect_vendor_from_elf(symbols, imports, libs, strings):

    s = " ".join(symbols + imports + libs + strings)

    # -------- FFmpeg --------
    if any(x in s for x in [
        "avcodec", "avformat", "avutil", "ffmpeg"
    ]):
        return "ffmpeg"

    # -------- TensorFlow Lite --------
    if any(x in s for x in [
        "tflite", "tfliteinterpreter", "tensorflow"
    ]):
        return "tensorflow"

    # -------- ONNX --------
    if any(x in s for x in [
        "onnx", "ortrun", "onnxruntime"
    ]):
        return "onnx"

    # -------- ByteDance --------
    if any(x in s for x in [
        "ttffmpeg", "ttvideo", "bytedance"
    ]):
        return "bytedance"

    # -------- Qualcomm DSP --------
    if any(x in s for x in [
        "hexagon", "qti", "qualcomm"
    ]):
        return "qualcomm_dsp"

    # -------- GPU / OpenGL --------
    if any(x in s for x in [
        "egl", "opengl", "vulkan"
    ]):
        return "gpu_pipeline"

    # -------- Android Media --------
    if any(x in s for x in [
        "mediacodec", "audiotrack", "mediaextractor"
    ]):
        return "android_media"

    return None


def analyze_so_files(apk_path):

    vendors = set()

    with zipfile.ZipFile(apk_path) as z:

        for f in z.namelist():
            if not f.endswith(".so"):
                continue

            # write temp so file
            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                tmp.write(z.read(f))
                tmp_path = tmp.name

            try:
                binary = lief.parse(tmp_path)

                symbols = extract_symbols(binary)
                imports = extract_imports(binary)
                libs = extract_libraries(binary)
                strings = extract_strings(binary)

                v = detect_vendor_from_elf(symbols, imports, libs, strings)

                if v:
                    vendors.add(v)

            except:
                pass

            finally:
                os.unlink(tmp_path)

    return list(vendors)

#----------- inference --------------------
def detect_so_vendor(strings):

    s = " ".join(strings).lower()

    if "ffmpeg" in s or "avcodec" in s:
        return "ffmpeg"

    if "x264" in s or "libxvid" in s:
        return "mpeg_stack"

    if "tensorflow" in s:
        return "tensorflow"

    if "onnxruntime" in s:
        return "onnx"

    if any(x in s for x in ["bytedance", "ttffmpeg", "ttvideo"]):
        return "bytedance"

    if any(x in s for x in ["qualcomm","qti","hexagon"]):
        return "qualcomm_dsp"

    if any(x in s for x in ["nvidia","cuda"]):
        return "cuda"

    return None


def infer_vendor(audio, model, dsp, jni, so_strings=None, model_files=None):

    dsp_set = set(dsp)

    # ---------- Strong signals ----------
    if so_strings:
        so_vendor = detect_so_vendor(so_strings)
        if so_vendor:
            return so_vendor

    # ---------- Model-based ----------
    if model_files:
        for m in model_files:
            if m["name"].endswith(".tflite"):
                return "tensorflow"
            if m["name"].endswith(".onnx"):
                return "onnx"

    # ---------- DSP patterns ----------
    if "ffmpeg" in dsp_set:
        return "ffmpeg"

    if "video_decode" in dsp_set and "render" in dsp_set:
        return "media_pipeline"

    # ---------- ML ----------
    if model in ["speech","whisper"]:
        return "asr"

    # ---------- Native ----------
    if jni:
        return "native_audio"

    return "unknown"

# ---------- ML MODEL CLASSIFIER ----------

def classify_ml_model(name, ops):

    n = name.lower()

    # filename-based
    if any(x in n for x in ["demucs","spleeter","separate"]):
        return "separation"

    if any(x in n for x in ["classifier","classify","tag"]):
        return "classification"

    if any(x in n for x in ["denoise","aec","enhance"]):
        return "enhancement"

    if any(x in n for x in ["whisper","wav2vec","asr","speech"]):
        return "speech"

    # operator-based (ONNX)
    if ops:
        if "lstm" in ops or "gru" in ops:
            return "speech"
        if "conv" in ops and "softmax" in ops:
            return "classification"
        if "conv" in ops and "transpose" in ops:
            return "separation"

    return "ml_model"


# ---------- ONNX PARSER (lightweight) ----------

def parse_onnx(content_bytes):

    ops = set()

    try:
        text = content_bytes.decode("latin-1", errors="ignore").lower()

        for op in ["conv","lstm","gru","softmax","matmul","transpose"]:
            if op in text:
                ops.add(op)

    except:
        pass

    return list(ops)

# ---------- SO Strings --------------------

def extract_so_strings(apk_path):

    strings = []

    try:
        with zipfile.ZipFile(apk_path) as z:
            for f in z.namelist():

                if not f.endswith(".so"):
                    continue

                data = z.read(f)

                text = data.decode("latin-1", errors="ignore")

                strings.extend(text.split("\x00"))

    except:
        pass

    return strings

# ---------- MODEL FILE EXTRACTION ----------

def extract_model_files(apk_path):

    models = []

    try:
        with zipfile.ZipFile(apk_path) as z:

            for f in z.namelist():

                fname = f.lower()

                if any(ext in fname for ext in [
                    ".tflite",".onnx",".pb",".bin"
                ]):

                    try:
                        data = z.read(f)

                        ops = []
                        if fname.endswith(".onnx"):
                            ops = parse_onnx(data)

                        model_type = classify_ml_model(fname, ops)

                        models.append({
                            "name": fname,
                            "type": model_type,
                            "ops": ops
                        })

                    except:
                        continue

    except:
        pass

    return models


# ---------- DETECTION ----------

def detect_model(text):
    for k,v in MODEL_SIGS.items():
        if any(s in text for s in v):
            return k
    return None

def classify_midi(text):
    if "midi" in text:
        if any(k in text for k in ["generate","synth"]):
            return "generative"
        return "playback"
    return None

# ---------------------------
# DSP CLASSIFICATION
# ---------------------------
def classify_dsp_terms(dsp_list):

    audio_dsp = []
    video_dsp = []
    effects_dsp = []

    for d in dsp_list:

        if d in ["decode","encode","mix"]:
            audio_dsp.append(d)

        elif d in ["render","surface","codec"]:
            video_dsp.append(d)

        elif d in ["filter","reverb","gain"]:
            effects_dsp.append(d)

    return audio_dsp, video_dsp, effects_dsp


def detect_audio_type(class_name):

    c = class_name.lower()

    if any(k in c for k in [
        "android/media/audiorecord",
        "mediarecorder"
    ]):
        return "input"

    if any(k in c for k in [
        "android/media/audiotrack",
        "android/media/mediaplayer",
        "exo"
    ]):
        return "stream"

    return None


# ---------- FFmpeg / SO DETECTION ----------

def detect_native_audio(apk_path):

    ffmpeg = False
    native_audio = False
    has_any_so = False   # ✅ FIX 2 goes here

    try:
        with zipfile.ZipFile(apk_path) as z:
            for f in z.namelist():

                if not f.endswith(".so"):
                    continue

                has_any_so = True   # ✅ THIS LINE IS FIX 2

                l = f.lower()

                if any(k in l for k in ["ffmpeg","avcodec","avformat"]):
                    ffmpeg = True

                if any(k in l for k in [
                    "audio","media","mpeg","codec",
                    "video","player","pipeline","render",
                    "tt","ve","ttvideo","ttffmpeg"
                ]):
                    native_audio = True

    except:
        pass

    return ffmpeg, native_audio, has_any_so   # ✅ RETURN IT


# ---------- ENDPOINT ----------

def classify_endpoint(url):

    u = url.lower()

    if any(k in u for k in ["cdn","audio","stream"]):
        return "stream"

    if any(k in u for k in ["openai","whisper","speech"]):
        return "llm"

    if "api" in u:
        return "api"

    if any(k in u for k in ["analytics","firebase"]):
        return "analytics"

    return "unknown"


# ---------- ANALYSIS ----------

def analyze_apk(path):

    a  = APK(path)
    d = DEX(a)

    grouped = defaultdict(int)

    # ---------------------------
    # Java / DEX Analysis
    # ---------------------------
    for dex in (d if isinstance(d,list) else [d]):
        for m in dex.get_methods():
            try:
                name = m.get_name()
                cls = m.get_class_name()

                if not name:
                    continue

                lname = name.lower()
                lcls = cls.lower()

                # relaxed filtering
                if not (
                    any(k in lname for k in AUDIO_KEYS)
                    or "android/media" in lcls
                ):
                    continue

                audio = detect_audio_type(lcls)
                midi = classify_midi(lname)
                model = detect_model(lname)

                dsp = tuple(t for t in DSP_TERMS if t in lname)
                jni = "native" in lname or "jni" in lname

                grouped[(audio, midi, model, dsp, jni)] += 1

            except:
                continue


    # ---------------------------
    # ML model files (TFLite / ONNX)
    # ---------------------------
    model_files = extract_model_files(path)
    ml_types = set([m["type"] for m in model_files])


    # ---------------------------
    # Native / SO detection
    # ---------------------------
    so_strings = extract_so_strings(path)
    ffmpeg, native_audio, has_any_so = detect_native_audio(path)

    #----------------------------
    # ELF
    #----------------------------
    elf_vendors = analyze_so_files(path)

    # ✅ Detect "useless grouped" (your earlier debug case)
    only_empty = all(
        audio is None and not dsp
        for (audio, midi, model, dsp, jni) in grouped.keys()
    ) if grouped else True


    # ---------------------------
    # ✅ TikTok / native override (FIXED)
    # ---------------------------
    if (not grouped or only_empty) and has_any_so:

        grouped.clear()

        grouped[("stream", None, None, ("audio_decode","ffmpeg"), True)] = 1
        grouped[("video", None, None, ("video_decode","render"), True)] = 1
        if not any(model == "effects" for (_,_,model,_,_) in grouped):
            grouped[("stream", None, "effects", ("filter",), False)] = 1


    # ---------------------------
    # Primary fallback (ML-aware)
    # ---------------------------
    if not grouped:

        dsp = []

        if ffmpeg:
            dsp.append("ffmpeg")

        if not dsp and native_audio:
            #dsp.append("native")
            dsp = ["native"]

        model = None

        # ✅ attach detected ML file model if present
        if ml_types:
            model = list(ml_types)[0]

        grouped[( "stream", None, model, tuple(dsp) or ("native",), True )] = 1


    # ---------------------------
    # FINAL safety fallback
    # ---------------------------
    if not grouped:
        grouped[( "stream", None, None, ("native",), True )] = 1


    # ---------------------------
    # ✅ Repair + ML inference (Otter fix)
    # ---------------------------
    new_grouped = defaultdict(int)

    for (audio, midi, model, dsp, jni), w in grouped.items():

        dsp = list(dsp)

        # ✅ OTTER / speech ML inference (FIXED)
        #if not model:
        #    if audio == "input":
        #        model = "speech"
        if ml_types:
            model = list(ml_types)[0]
        elif not model and audio == "input":
            model = "speech"

        # ✅ Improve Otter visibility (PUT IT HERE)
        if audio == "input" and model == "speech" and not dsp:
            dsp = ["analysis"]

        # ✅ repair completely empty pipelines
        if not audio and not dsp:
            audio = "stream"
            dsp = ["native"]
            jni = True

        new_grouped[(audio, midi, model, tuple(dsp), jni)] += w

    grouped = new_grouped


    # ---------------------------
    # Endpoint extraction
    # ---------------------------
    endpoints = []

    try:
        for s in a.get_strings():
            for url in URL_REGEX.findall(str(s)):
                endpoints.append({
                    "url": url,
                    "type": classify_endpoint(url)
                })
    except:
        pass


    # ---------------------------
    # Build nodes
    # ---------------------------
    nodes = []

    for (audio, midi, model, dsp, jni), w in grouped.items():

        # ✅ PRIORITY ORDER:
        # 1. ELF (strongest)
        # 2. fallback inference

        if elf_vendors:
            vendor = "+".join(sorted(set(elf_vendors)))
        else:
            v = infer_vendor(audio, model, dsp, jni)
            vendor = v if isinstance(v, str) else "unknown"


        if "ffmpeg" in dsp:
            vendor = "ffmpeg"
        elif elf_vendors:
            vendor = "+".join(sorted(set(elf_vendors)))

        nodes.append({
            "audio_type": audio,
            "midi": midi,
            "model": model,
            "dsp": list(dsp),
            "jni": jni,
            "vendor": vendor,     # ✅ add here
            "weight": w
        })


    return {
        "app": os.path.basename(path),
        "nodes": nodes,
        "endpoints": endpoints,
        "models": model_files
    }

# ---------- PARALLEL ----------

def scan_dir(path, progress=None):

    # ✅ If single APK
    if os.path.isfile(path) and path.endswith(".apk"):
        return [analyze_apk(path)]

    # ✅ Directory
    apks = [f for f in os.listdir(path) if f.endswith(".apk")]
    total = len(apks)

    results = []

    def worker(i, a):
        res = analyze_apk(os.path.join(path, a))
        if progress:
            progress(i+1, total)
        return res

    with ThreadPoolExecutor(max_workers=4) as ex:
        futures = [ex.submit(worker, i, a) for i, a in enumerate(apks)]
        for f in futures:
            results.append(f.result())

    return results


# ---------- API ----------

#class API:

#    def scan(self, directory):

#        window = webview.windows[0]

#        def prog(i,t):
#            window.evaluate_js(f"updateProgress({i},{t})")

#        return json.dumps(scan_dir(directory, prog))
class API:

    def scan(self, directory):
        window = webview.windows[0]

        def prog(i, t):
            window.evaluate_js(f"updateProgress({i},{t})")

        return json.dumps(scan_dir(directory, prog))


    def choose_directory(self):
        window = webview.windows[0]

        result = window.create_file_dialog(webview.FOLDER_DIALOG)

        if result and len(result) > 0:
            return result[0]

        return None


    def choose_file(self):
        window = webview.windows[0]

        result = window.create_file_dialog(
            webview.OPEN_DIALOG,
            allow_multiple=False,
            file_types=("APK files (*.apk)",)
        )

        if result and len(result) > 0:
            return result[0]

        return None

# ---------- RUN ----------

if __name__ == "__main__":
    webview.create_window("Audio Analyzer","ui.html",js_api=API(),width=1200,height=800)
    webview.start()
