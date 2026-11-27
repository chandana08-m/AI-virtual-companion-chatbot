# ============================================================== 
# app.py — Hybrid Local Mental Health Chatbot (Local-only improved)
# RAG + Local Seq2Seq + Confidence Based Selection + Gibberish detection
# ==============================================================

import difflib
from http.client import responses
import os
import traceback
import time
import random
import re
from typing import List, Tuple

import numpy as np
import torch
import faiss
import pickle
import nltk
from flask import Flask, render_template, request, session, redirect, url_for, jsonify, send_file,json
from fuzzywuzzy import fuzz

from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM,AutoModelForSequenceClassification,pipeline
from langdetect import detect
from deep_translator import GoogleTranslator
from gtts import gTTS
from textblob import TextBlob
import torch.nn.functional as F
import speech_recognition as sr
import pyttsx3
from deep_translator import GoogleTranslator
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate
import pandas as pd
from difflib import SequenceMatcher
from deep_translator import GoogleTranslator
import random, json, traceback
from flask import request, jsonify, session


# ----------------- CONFIG (edit paths if necessary) -----------------
MODEL_PATH = r"C:\Users\Vyshini.BM\Desktop\miniproject\Mental-health-Chatbot\model\empathy_model_v2"
RAG_STORE_PATH = r"C:\Users\Vyshini.BM\Desktop\miniproject\Mental-health-Chatbot\rag_store.pkl"


from difflib import get_close_matches



# Devicewith open(RAG_STORE_PATH, "rb") as f:

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Text-based emotion detection model (DistilBERT)
print("Loading Emotion Detection Model...")
model_name = "joeddav/distilbert-base-uncased-go-emotions-student"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

detect_emotion = pipeline(
    "text-classification", 
    model=model, 
    tokenizer=tokenizer, 
    top_k=1
)
print("Emotion model loaded.")

import speech_recognition as sr
import pyttsx3

engine = pyttsx3.init()
engine.setProperty('rate', 170)
engine.setProperty('volume', 1.0)

def speak(text):
    engine.say(text)
    engine.runAndWait()

def recognize_speech():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Speak now...")
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        audio = recognizer.listen(source)
    try:
        return recognizer.recognize_google(audio)
    except Exception:
        return None

# Flask
app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = "replace_this_with_a_real_secret"

# Downloads
nltk.download("punkt", quiet=True)



# Load RAG store (faiss index + dataframe)
if not os.path.exists(RAG_STORE_PATH):
    raise FileNotFoundError(f"RAG store not found at: {RAG_STORE_PATH}. Run rag_index.py first.")

with open(RAG_STORE_PATH, "rb") as f:
    faiss_index, rag_df,embeddings = pickle.load(f)

if "supporter_response" not in rag_df.columns:
    raise KeyError("rag_df must contain 'supporter_response' column for retrieval.")

documents = rag_df["supporter_response"].astype(str).tolist()
print("Loaded RAG store. Dataset size:", len(rag_df))

# Embedding model (should match index building)
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Load local seq2seq model/tokenizer (HF)
local_tokenizer = None
local_model = None
if os.path.exists(MODEL_PATH):
    try:
        print("Loading local tokenizer and model from:", MODEL_PATH)
        local_tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
        local_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH, local_files_only=True).to(device)
        print("Local model loaded successfully.")
    except Exception as e:
        print("Failed to load local model:", e)
        local_tokenizer, local_model = None, None
else:
    print("Local model path does not exist at:", MODEL_PATH)

# ----------------- Utilities -----------------
def detect_sentiment_label(text: str) -> str:
    try:
        p = TextBlob(text).sentiment.polarity
        if p >= 0.5:
            return "very positive"
        if p >= 0.15:
            return "positive"
        if p <= -0.5:
            return "very negative"
        if p <= -0.15:
            return "negative"
        return "neutral"
    except Exception:
        return "neutral"

def detect_language(text: str) -> str:
    try:
        detected = detect(text)
        return detected
    except Exception:
        return "en"

def translate_to_lang(text_en: str, target_lang: str) -> str:
    try:
        if target_lang.startswith("en"):
            return text_en
        return GoogleTranslator(source="en", target=target_lang).translate(text_en)
    except Exception as e:
        print("Translate error:", e)
        return text_en

def cleanup_repetition(text: str) -> str:
    parts = [p.strip() for p in text.split('.') if p.strip()]
    if not parts:
        return text
    if len(parts) >= 2 and parts[0] == parts[1]:
        parts = [parts[0]] + parts[2:]
    out = '. '.join(parts)
    if text.endswith('.'):
        out = out + '.'
    return out

# simple gibberish detector: very short, lots of non-letter chars, long repeated char sequences
GIBBERISH_NONLETTER_RATIO = 0.5
def detect_gibberish(text: str) -> bool:
    if not text or len(text.strip()) < 2:
        return True
    # too many non-alphanumeric
    non_letters = len(re.findall(r'[^A-Za-z0-9\s]', text))
    if len(text) > 0 and (non_letters / len(text)) > GIBBERISH_NONLETTER_RATIO:
        return True
    # repeated char sequences like "aaaaaaa" or "kkkkkkkk"
    if re.search(r'(.)\1{6,}', text):
        return True
    # token ratio: if <2 meaningful tokens
    tokens = [t for t in re.findall(r"[A-Za-z0-9]+", text)]
    if len(tokens) <= 1 and len(text.strip()) <= 4:
        return True
    return False

# ----------------- RAG retrieval (improved) -----------------
def rag_top(query: str, k: int = 3) -> Tuple[List[str], float]:
    # FAISS search
    q_emb = embedder.encode([query], convert_to_numpy=True).astype("float32")
    D, I = faiss_index.search(q_emb, k)
    retrieved = []
    for idx in I[0]:
        if 0 <= idx < len(documents):
            retrieved.append(documents[int(idx)])
    # compute cosine similarity between query and retrieved examples (more reliable)
    if retrieved:
        try:
            retrieved_embs = embedder.encode(retrieved, convert_to_numpy=True).astype("float32")
            # util.cos_sim returns numpy or torch; convert to numpy
            sims = util.cos_sim(q_emb, retrieved_embs)  # shape (1,k)
            # get maximum similarity found
            if hasattr(sims, "cpu"):
                sims_val = sims.cpu().numpy()
            else:
                sims_val = np.array(sims)
            max_sim = float(np.max(sims_val))
        except Exception as e:
            print("Error computing cosine sims:", e)
            max_sim = 0.0
    else:
        max_sim = 0.0
    return retrieved, max_sim

# ----------------- Local model generation & confidence -----------------
def run_local_model_and_confidence(prompt_text: str, max_new_tokens: int = 120) -> Tuple[str, float]:
    if local_model is None or local_tokenizer is None:
        return "", 0.0
    try:
        inputs = local_tokenizer(prompt_text, return_tensors="pt", truncation=True, padding=True, max_length=512).to(device)
        outputs = local_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            output_scores=True,
            return_dict_in_generate=True,
            eos_token_id=(local_tokenizer.eos_token_id if local_tokenizer.eos_token_id is not None else local_tokenizer.sep_token_id)
        )
        seq = outputs.sequences[0].tolist()
        scores = outputs.scores  # list of logits tensors per generated step
        probs = []
        for i, logits in enumerate(scores):
            logits_vec = logits[0] if logits.dim() == 2 else logits
            probs_t = F.softmax(logits_vec, dim=-1)
            chosen = seq[-len(scores) + i] if len(scores) <= len(seq) else seq[i]
            probs.append(float(probs_t[chosen].item()))
        conf = float(sum(probs) / len(probs)) if probs else 0.0
        decoded = local_tokenizer.decode(outputs.sequences[0], skip_special_tokens=True)
        decoded = cleanup_repetition(decoded)
        return decoded.strip(), conf
    except Exception as e:
        print("Local model generate error:", e)
        traceback.print_exc()
        return "", 0.0
    
import string

def normalize(text):
    return text.lower().translate(str.maketrans('', '', string.punctuation)).strip()


# ----------------- Routes -----------------
@app.route("/", methods=["GET"])
def home():
    return redirect(url_for("login"))

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = (request.form.get("password") or "").strip()
        language = request.form.get("language")  # 'en' or 'kn'

        if not username or not language:
            return render_template("login.html", error="Please enter a username and select a language.")

        # store in session
        session["username"] = username
        session["language"] = language
        session["chat_history"] = []

        return redirect(url_for("chat"))

    return render_template("login.html")


@app.route("/chat", methods=["GET"])
def chat():
    if "username" not in session:
        return redirect(url_for("login"))
    return render_template("chat.html", username=session.get("username"))

@app.route("/logout")
def logout():
    session.clear()
    return render_template("logout.html")

@app.route("/predict", methods=['POST'])
def predict():
    try:
        data = request.get_json() or {}
        user_input = (data.get("message") or "").lower().strip()
        history = session.get("chat_history", [])
        user_lang = session.get("language", "en")
        username = session.get("username", "friend")

        print(f"[DEBUG] Received user input: {user_input}")

        if not user_input:
            return jsonify({"response": "I didn't catch that — could you rephrase?"})

        # ---------------------------
        # GREETING CHECK
        # ---------------------------
        greetings = ["hi", "hii", "hiii", "hey", "hello", "helo", "hola"]
        farewells = ["bye", "goodbye", "see you", "take care", "tata", "bye bye"]

        if any(word in user_input.split() for word in greetings):
            reply = f"Hi {username}  How are you feeling today?"
            history.extend([f"User: {user_input}", f"Supporter: {reply}"])
            session["chat_history"] = history[-300:]
            print("[DEBUG] Matched greeting")
            return jsonify({"response": reply, "used": "greeting"})

        if any(word in user_input for word in farewells):
            reply = random.choice([
                "Take care 🌿 Stay strong.",
                "Goodbye! I’m always here if you need someone to talk to .",
                "See you again soon! Remember you matter "
            ])
            history.extend([f"User: {user_input}", f"Supporter: {reply}"])
            session["chat_history"] = history[-300:]
            return jsonify({"response": reply, "used": "farewell"})

        # ---------------------------
        # EMOTION DETECTION
        # ---------------------------
        try:
            translated_for_emotion = GoogleTranslator(source="auto", target="en").translate(user_input)
        except:
            translated_for_emotion = user_input

        raw_emotions = detect_emotion(translated_for_emotion)[0]
        best_em = max(raw_emotions, key=lambda x: x["score"])
        detected_emotion = best_em["label"].lower()

        print(f"[DEBUG] Detected Emotion: {detected_emotion}")

        final_reply = None

        # ---------------------------
        # KANNADA DATASET CHECK
        # ---------------------------
        if user_lang == "kn":
            with open(r"C:\Users\Vyshini.BM\Desktop\miniproject\Mental-health-Chatbot\kannada_empathy_dataset.json","r", encoding="utf-8") as kf:
                kannada_data = json.load(kf)
            print(type(kannada_data))
            print(kannada_data[:2])


            best_match = None
            best_score = 0.0

            for item in kannada_data:
                roman_pattern = item.get("roman_input", "").lower()
                ratio = fuzz.ratio(user_input.lower(), roman_pattern) / 100.0

                if ratio > best_score:
                    best_score = ratio
                    best_match = item

            if best_match and best_score >= 0.70:
                final_reply = best_match["supporter_response"]
                print(f"[DEBUG] Kannada dataset matched | Score: {best_score}")

                # return Kannada response
                history.extend([f"User: {user_input}", f"Supporter: {final_reply}"])
                session["chat_history"] = history[-300:]
                return jsonify({"response": final_reply, "used": "kannada_dataset", "confidence": best_score})

            print("[DEBUG] Kannada dataset not matched → Fallback to English intent/RAG")
            user_input_en = GoogleTranslator(source="auto", target="en").translate(user_input)

        else:
            user_input_en = user_input

        # --------------------------------
        # ENGLISH INTENT MATCHING
        # --------------------------------
        with open(r"C:\Users\Vyshini.BM\Desktop\miniproject\Mental-health-Chatbot\intents.json", "r", encoding="utf-8") as f:
            intents = json.load(f)["intents"]

        best_intent = None
        best_score = 0.0

        for intent in intents:
            patterns = intent.get("patterns", [])
            for pattern in patterns:
                    score = difflib.SequenceMatcher(None, user_input_en, pattern.lower()).ratio()
                    if score > best_score:
                        best_score = score
                        best_intent = intent


        if best_intent and best_score >= 0.50:
            final_reply = random.choice(best_intent["responses"])
            print(f"[DEBUG] English Intent Matched | Score: {best_score}")

        else:
            # --------------------------------
            # RAG / Local Model fallback
            # --------------------------------
            print("[DEBUG] Falling back to RAG / Local model")

            rag_query = " ".join([h.replace("User: ", "") for h in history[-5:]] + [user_input_en])
            retrieved, rag_score = rag_top(rag_query, k=3)
            model_reply, local_conf = run_local_model_and_confidence(
                f"You are an empathetic supporter. The user feels {detected_emotion}.\nUser: {user_input_en}\nSupporter:"
            )

            if retrieved and rag_score >= 0.85:
                final_reply = retrieved[0]
            elif local_conf >= 0.35:
                final_reply = model_reply
            else:
                final_reply = "I'm here for you. Would you like to share more?"

        # ---------------------------
        # KANNADA TRANSLATE BACK
        # ---------------------------
        if user_lang == "kn":
            final_reply = GoogleTranslator(source="en", target="kn").translate(final_reply)

        history.extend([f"User: {user_input}", f"Supporter: {final_reply}"])
        session["chat_history"] = history[-300:]

        return jsonify({"response": final_reply})

    except Exception as e:
        print("Error:", e)
        traceback.print_exc()
        return jsonify({"response": "Server crashed. Please try again."}, 500)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
