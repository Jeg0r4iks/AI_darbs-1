import os
from huggingface_hub import InferenceClient
from typing import List, Dict
from dotenv import load_dotenv

# .env faila ielāde (API tokenam). 
load_dotenv()

class TextProcessor:
    
    def __init__(self, hf_token: str = None):
        self.client = InferenceClient(token=hf_token)
        
        # Izmantotie modeļi. 
        self.summarization_model = "facebook/bart-large-cnn"
        self.text_generation_model = "Qwen/Qwen2.5-72B-Instruct"
    
    def read_text_file(self, file_path: str) -> str:
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except FileNotFoundError:
            print(f"Kļūda: Fails '{file_path}' nav atrasts!")
            return ""
        except Exception as e:
            print(f"Kļūda lasot failu: {e}")
            return ""
    
    def summarize_text(self, text: str) -> str:
        try:
            
            # Summarization pieprasījums (modelis). 
            summary = self.client.summarization(
                text,
                model=self.summarization_model
            )
            
            return summary.summary_text
            
        except Exception as e:
            print(f"Kļūda apkopojot tekstu: {e}")
            return f"Neizdevās apkopot tekstu. Kļūda: {str(e)}"
    
    def extract_keywords(self, text: str, num_keywords: int) -> List[str]:
        try:
            # Teksta saisināšana, ja nepieciešams
            text_sample = text[:700] if len(text) > 700 else text
            
            # Chat_completion pieprasījums
            try:
                messages = [
                    {
                        "role": "user",
                        "content": f"Izvelc {num_keywords} vissvarīgākos atslēgvārdus no šī teksta. Atgrieziet tikai atslēgvārdus, atdalītus ar komatiem:\n\n{text_sample}"
                    }
                ]
                
                response = self.client.chat_completion(
                    messages=messages,
                    model=self.text_generation_model,
                    max_tokens=150,
                    temperature=0.3
                )
                
                keywords_text = response.choices[0].message.content.strip()
                
                # Atbildes apstrāde
                keywords = []
                if ',' in keywords_text:
                    keywords = [k.strip() for k in keywords_text.split(',')]
                elif '\n' in keywords_text:
                    keywords = [k.strip() for k in keywords_text.split('\n') if k.strip()]
                else:
                    keywords = [keywords_text]
                
                # Atbildes filtrēšana un ierobežošana
                keywords = [k for k in keywords if k and len(k) > 2][:num_keywords]
                
                if len(keywords) >= num_keywords:
                    print(f" Ir atrasti {len(keywords)} atslēgvārdi")
                    return keywords
                else:
                    print(f" AI modelis atrada tikai {len(keywords)} atslēgvārdus")
                    return keywords
                    
            except Exception as e:
                print(f" Kļūda: {str(e)}")
                return []
            
        except Exception as e:
            print(f" Kļūda izvelkot atslēgvārdus: {str(e)}")
            return []
    
    def generate_quiz(self, text: str, num_questions: int = 3) -> List[Dict]:
        try:            
            text_sample = text[:700] if len(text) > 700 else text
            
            # Chat_completion pieprasījums
            try:
                messages = [
                    {
                        "role": "user",
                        "content": f"""Pamatojoties uz šo tekstu, izveido {num_questions} testa jautājumus. Katram jautājumam norādi:
- Jautājuma aprakstu
- Atbilžu variantus A, B, C, D
- Atzīmē pareizo atbildi ar [PAREIZI]

Teksts: {text_sample}

Formāts:
Q1: [jautājums]
A) [variants]
B) [variants]
C) [variants] [PAREIZI]
D) [variants]"""
                    }
                ]
                
                response = self.client.chat_completion(
                    messages=messages,
                    model=self.text_generation_model,
                    max_tokens=800,
                    temperature=0.7
                )
                
                # Atbildes apstrāde
                content = response.choices[0].message.content
                questions = self._parse_quiz_response(content)
                
                if questions and len(questions) > 0:
                    print(f" Ir izveidoti {len(questions)} jautājumi")
                    return questions
                else:
                    print(f" AI modelis nevarēja izveidot jautājumus")
                    return []
                    
            except Exception as e:
                print(f" Kļūda: {str(e)}")
                return []
            
        except Exception as e:
            print(f" Kļūda ģenerējot jautājumus: {str(e)}")
            return []
    
    def _parse_quiz_response(self, response: str) -> List[Dict]:
        questions = []
        lines = response.strip().split('\n')
        
        current_question = None
        current_options = []
        correct_answer = None
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Jautājums
            if line.startswith('Q') and ':' in line:
                # Iepriekšejā jautājuma pievienošana
                if current_question and current_options:
                    questions.append({
                        'question': current_question,
                        'options': current_options,
                        'correct': correct_answer
                    })
                
                current_question = line.split(':', 1)[1].strip()
                current_options = []
                correct_answer = None
            
            # Atbilžu varianti
            elif line.startswith(('A)', 'B)', 'C)', 'D)')):
                option_letter = line[0]
                option_text = line[2:].strip()
                
                # Pareizās atbildes noteikšana
                if '[PAREIZI]' in option_text or '[CORRECT]' in option_text:
                    option_text = option_text.replace('[PAREIZI]', '').replace('[CORRECT]', '').strip()
                    correct_answer = option_letter
                
                current_options.append(f"{option_letter}) {option_text}")
        
        # Pēdejā jautājuma pievienošana
        if current_question and current_options:
            questions.append({
                'question': current_question,
                'options': current_options,
                'correct': correct_answer
            })
        
        return questions


def print_separator():
    print("\n" + "="*80 + "\n")


def main():
    print("="*78)
    print("TEKSTA APSTRĀDES PROGRAMMA")
    print("="*78)
    
    # API tokena iegūšana no .env faila
    hf_token = os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN")
    
    processor = TextProcessor(hf_token=hf_token)
    
    # Faila nolasīšana
    file_path = input(" Ievadiet teksta faila ceļu: ").strip()
    
    if not file_path:
        file_path = "sample_text.txt"
    
    text = processor.read_text_file(file_path)
    
    if not text:
        print(" Nav teksta ko apstrādāt.")
        return
    
    print(f"\n Teksta garums: {len(text)} simboli")
    print(f"\n Oriģinālais teksts:\n{'-'*80}\n{text[:300]}...\n{'-'*80}")
    
    # Teksta apkopojums
    print_separator()
    print("Teksta apkopojums")
    summary = processor.summarize_text(text)
    print(f"\n Apkopojums:\n{'-'*80}\n{summary}\n{'-'*80}")
    
    # Atslēgvārdu izvēle
    print_separator()
    print("Atslēgvārdu izvēle")
    
    try:
        num_keywords = int(input("\n Atslēgvārdu skaits: ").strip() or "5")
    except ValueError:
        num_keywords = 5
        print(f"Izmantošu noklusējumu: {num_keywords} atslēgvārdi")
    
    keywords = processor.extract_keywords(text, num_keywords)
    print(f"\n Atslēgvārdi:")
    for i, keyword in enumerate(keywords, 1):
        print(f"  {i}. {keyword}")
    
    # Testa jautājumu ģenerēšana
    print_separator()
    print("Testa jautājumi")
    
    try:
        num_questions = int(input("\nCik jautājumus ģenerēt? ").strip() or "3")
    except ValueError:
        num_questions = 3
        print(f"Izmantošu noklusējumu: {num_questions} jautājumi")
    
    quiz = processor.generate_quiz(text, num_questions)
    
    print(f"\n Ģenerēti {len(quiz)} jautājumi:\n")
    
    for i, q in enumerate(quiz, 1):
        if 'error' in q:
            print(f" Kļūda: {q['error']}")
            continue
            
        print(f"Jautājums {i}: {q['question']}")
        for option in q['options']:
            print(f"  {option}")
        if q['correct']:
            print(f" Pareizā atbilde: {q['correct']}")
        print()
    
    print_separator()

if __name__ == "__main__":
    main()
