#!/usr/bin/env python3
"""
Create a terminology glossary for consistent translation of key terms.
"""

import pandas as pd
import json
from pathlib import Path
from collections import Counter

def create_glossary():
    """Create a terminology glossary from the dataset."""
    print("Creating terminology glossary...")
    
    # Load the dataset
    df = pd.read_csv("data/train_en_tr.csv")
    
    # Common technical/business terms that should be consistent
    glossary_terms = {
        # Business terms
        "company": "şirket",
        "business": "iş",
        "customer": "müşteri",
        "service": "hizmet",
        "product": "ürün",
        "price": "fiyat",
        "cost": "maliyet",
        "profit": "kar",
        "revenue": "gelir",
        "market": "pazar",
        "sales": "satış",
        "marketing": "pazarlama",
        "management": "yönetim",
        "strategy": "strateji",
        "project": "proje",
        "team": "takım",
        "meeting": "toplantı",
        "report": "rapor",
        "data": "veri",
        "information": "bilgi",
        "system": "sistem",
        "technology": "teknoloji",
        "software": "yazılım",
        "application": "uygulama",
        "website": "web sitesi",
        "internet": "internet",
        "email": "e-posta",
        "phone": "telefon",
        "address": "adres",
        "office": "ofis",
        "building": "bina",
        "department": "departman",
        "position": "pozisyon",
        "job": "iş",
        "work": "çalışma",
        "employee": "çalışan",
        "manager": "müdür",
        "director": "direktör",
        "president": "başkan",
        "CEO": "CEO",
        "CFO": "CFO",
        "CTO": "CTO",
        
        # Time terms
        "today": "bugün",
        "tomorrow": "yarın",
        "yesterday": "dün",
        "week": "hafta",
        "month": "ay",
        "year": "yıl",
        "time": "zaman",
        "hour": "saat",
        "minute": "dakika",
        "second": "saniye",
        "morning": "sabah",
        "afternoon": "öğleden sonra",
        "evening": "akşam",
        "night": "gece",
        "weekend": "hafta sonu",
        "holiday": "tatil",
        "vacation": "tatil",
        
        # Common verbs
        "go": "gitmek",
        "come": "gelmek",
        "see": "görmek",
        "know": "bilmek",
        "think": "düşünmek",
        "want": "istemek",
        "need": "ihtiyaç duymak",
        "like": "beğenmek",
        "love": "sevmek",
        "help": "yardım etmek",
        "work": "çalışmak",
        "study": "çalışmak",
        "learn": "öğrenmek",
        "teach": "öğretmek",
        "buy": "satın almak",
        "sell": "satmak",
        "give": "vermek",
        "take": "almak",
        "make": "yapmak",
        "do": "yapmak",
        "say": "söylemek",
        "tell": "anlatmak",
        "ask": "sormak",
        "answer": "cevap vermek",
        "find": "bulmak",
        "look": "bakmak",
        "listen": "dinlemek",
        "read": "okumak",
        "write": "yazmak",
        "speak": "konuşmak",
        "talk": "konuşmak",
        "call": "aramak",
        "send": "göndermek",
        "receive": "almak",
        "open": "açmak",
        "close": "kapatmak",
        "start": "başlamak",
        "stop": "durmak",
        "finish": "bitirmek",
        "continue": "devam etmek",
        "try": "denemek",
        "use": "kullanmak",
        "get": "almak",
        "put": "koymak",
        "move": "hareket etmek",
        "walk": "yürümek",
        "run": "koşmak",
        "drive": "sürmek",
        "fly": "uçmak",
        "eat": "yemek",
        "drink": "içmek",
        "sleep": "uyumak",
        "wake": "uyanmak",
        "live": "yaşamak",
        "die": "ölmek",
        "born": "doğmak",
        "grow": "büyümek",
        "change": "değişmek",
        "become": "olmak",
        "seem": "görünmek",
        "feel": "hissetmek",
        "look": "görünmek",
        "appear": "görünmek",
        "happen": "olmak",
        "meet": "buluşmak",
        "visit": "ziyaret etmek",
        "travel": "seyahat etmek",
        "arrive": "varmak",
        "leave": "ayrılmak",
        "return": "dönmek",
        "stay": "kalmak",
        "wait": "beklemek",
        "hope": "umut etmek",
        "wish": "dilemek",
        "believe": "inanmak",
        "remember": "hatırlamak",
        "forget": "unutmak",
        "understand": "anlamak",
        "explain": "açıklamak",
        "show": "göstermek",
        "hide": "gizlemek",
        "choose": "seçmek",
        "decide": "karar vermek",
        "agree": "katılmak",
        "disagree": "katılmamak",
        "accept": "kabul etmek",
        "refuse": "reddetmek",
        "allow": "izin vermek",
        "prevent": "engellemek",
        "avoid": "kaçınmak",
        "include": "dahil etmek",
        "exclude": "hariç tutmak",
        "contain": "içermek",
        "consist": "oluşmak",
        "depend": "bağlı olmak",
        "belong": "ait olmak",
        "own": "sahip olmak",
        "have": "sahip olmak",
        "be": "olmak",
        "is": "dır/dir",
        "are": "dır/dir",
        "was": "idi",
        "were": "idi",
        "will": "ecek/acak",
        "would": "erdi/ardı",
        "can": "ebilir/abilir",
        "could": "ebilirdi/abilirdi",
        "should": "meli/malı",
        "must": "meli/malı",
        "may": "ebilir/abilir",
        "might": "ebilir/abilir"
    }
    
    # Save glossary
    glossary_path = Path("data/terminology_glossary.json")
    with open(glossary_path, 'w', encoding='utf-8') as f:
        json.dump(glossary_terms, f, indent=2, ensure_ascii=False)
    
    print(f"Glossary created with {len(glossary_terms)} terms")
    print(f"Saved to: {glossary_path}")
    
    # Show sample terms
    print("\nSample glossary terms:")
    sample_terms = list(glossary_terms.items())[:10]
    for en, tr in sample_terms:
        print(f"  {en} → {tr}")
    
    return glossary_path

if __name__ == "__main__":
    create_glossary()
