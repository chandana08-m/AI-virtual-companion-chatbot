from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

# Public version
model_name = "joeddav/distilbert-base-uncased-go-emotions-student"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

detect_emotion = pipeline("text-classification", model=model, tokenizer=tokenizer, top_k=1)
