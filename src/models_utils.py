import evaluate
import numpy as np
import re
import os


def load_prompts():
    """Load prompt templates from data/prompts directory"""
    prompts = {}
    prompt_dir = os.path.join(os.path.dirname(__file__), "..", "data", "prompts")
    
    # Load each prompt template
    for prompt_file in ["context_only.txt", "context_and_answer.txt", "generate_qa_pair.txt"]:
        prompt_path = os.path.join(prompt_dir, prompt_file)
        if os.path.exists(prompt_path):
            with open(prompt_path, 'r', encoding='utf-8') as f:
                prompts[prompt_file.replace('.txt', '')] = f.read().strip()
        else:
            print(f"Warning: Prompt file {prompt_path} not found")
    
    return prompts

# Load prompts at module level
PROMPTS = load_prompts()


def format_prompt(example, use_answer=False, generate_answer=False):
    """Format the prompt for question generation using new prompt templates"""
    # Determine which prompt template to use based on parameters
    if use_answer:
        prompt_template = PROMPTS.get("context_and_answer", "")
    elif generate_answer:
        prompt_template = PROMPTS.get("generate_qa_pair", "")
    else:
        prompt_template = PROMPTS.get("context_only", "")
    
    # Replace context placeholder
    prompt = prompt_template.replace("{contexto}", example['context'])
    
    # Replace answer placeholder if needed
    if use_answer and "{resposta_alvo}" in prompt:
        prompt = prompt.replace("{resposta_alvo}", example['answers'])
    
    return prompt

def process_dataset(examples, tokenizer, max_length=512, use_answer=False, generate_answer=False):
    """Process and tokenize dataset examples"""
    prompts = []
    for i in range(len(examples['abstract_translated_pt'])):
        example = {
            'context': examples['abstract_translated_pt'][i],
            'answers': examples['answer_pt_origin'][i],
            'question': examples['question_pt_origin'][i]
        }
        prompts.append(format_prompt(example, use_answer, generate_answer) + tokenizer.eos_token)

    tokenized = tokenizer(
        prompts,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors="pt"
    )

    return tokenized

def convert_to_chat_template(context, prompt_template, answer=None, question=None,
                             generate_answer=False, training=False, tokenizer=None):
    """Convert the data to a chat template format"""

    prompt = prompt_template.replace("{contexto}", context)

    if answer is not None:
        prompt = prompt.replace("{resposta_alvo}", answer)

    messages = [
        {"role": "user", "content": prompt}
    ]
    
    if training and question:
        # If we're training to generate QA pairs and have an answer
        if generate_answer and answer and training:
            messages.append({"role": "assistant", "content": f"PERGUNTA: {question}\nRESPOSTA: {answer}"})
        else:
            messages.append({"role": "assistant", "content": f"PERGUNTA: {question}"})

    sample_conversation = tokenizer.apply_chat_template(messages, tokenize=False)
    return {"text": sample_conversation, "messages": messages, "question": question}


def compute_metrics(eval_preds, tokenizer):
    """Compute evaluation metrics for the model"""
    rouge = evaluate.load("rouge")
    
    preds, labels = eval_preds

    if isinstance(preds, tuple):
        preds = preds[0]

    # Replace -100 in the preds as we can't decode them
    preds = np.where(preds != -100, preds, tokenizer.pad_token_id)

    # Replace -100 in the labels as we can't decode them
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

    # Decode predictions and references
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    # Compute ROUGE scores
    result = rouge.compute(
        predictions=decoded_preds,
        references=decoded_labels,
        rouge_types=["rougeL"]
    )

    del decoded_preds
    del decoded_labels
    return {'rogueL': result['rougeL']}

def preprocess_logits_for_metrics(logits, labels):
    """Preprocess logits for metrics computation"""
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)

def clean_extracted_text(text):
    """Clean extracted question or answer text, specifically for qwen3 0.6b outputs"""
    if not text:
        return ""
    
    # Remove leading/trailing whitespace and newlines
    text = text.strip()
    
    # Remove ** characters at the beginning and end (common in qwen3 outputs)
    text = re.sub(r'^\*\*\s*', '', text)
    text = re.sub(r'\s*\*\*$', '', text)
    text = re.sub(r'\*\*', '', text)  # Remove all ** characters
    
    # Remove common prefixes that might have been included
    prefixes_to_remove = [
        r'^(Pergunta|PERGUNTA|Question):\s*',
        r'^(Resposta|RESPOSTA|Answer|RESPONSA):\s*',
        r'^(AÇÃO|AÇÃo):\s*',
    ]
    
    for prefix in prefixes_to_remove:
        text = re.sub(prefix, '', text, flags=re.IGNORECASE)
    
    # Clean up remaining text
    text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
  
    return text

def extract_single_response(text, extract_qa_pair=False):
    """
    Extract question and answer from generated text.
    Enhanced to handle qwen3 0.6b model outputs with improved regex patterns.
    """
    if not text or not text.strip():
        return {"question": None, "answer": None} if extract_qa_pair else {"question": None}
    
    # Remove "assistant\n\n" prefix if present
    if text.startswith('assistant\n\n'):
        text = text[len('assistant\n\n'):]
    elif text.startswith('assistant\n'):
        text = text[len('assistant\n'):]
    
    # # Clean the prediction text
    text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
    text = re.sub(r'\n\s*\n', '\n\n', text)  # Normalize newlines
    text = text.strip()

    # Pattern 1: **Pergunta:** and **Resposta:** format (common in qwen3 0.6b)
    pergunta_match = re.search(r'\*\*Pergunta:\*\*\s*(.+?)(?:\n\n|\*\*Resposta:\*\*|$)', text, re.DOTALL | re.IGNORECASE)
    if pergunta_match:
        question = clean_extracted_text(pergunta_match.group(1))

        if extract_qa_pair:
            # Look for corresponding answer
            resposta_match = re.search(r'\*\*Resposta:\*\*\s*(.+?)(?:\n\n|\*\*Pergunta:\*\*|$)', text, re.DOTALL | re.IGNORECASE)
            if resposta_match:
                answer = clean_extracted_text(resposta_match.group(1))
                return {"question": question, "answer": answer}
            else:
                return {"question": question, "answer": ""}
        else:
            return {"question": question}

    # Pattern 2: Plain Pergunta: and Resposta: (without ** markers)
    pergunta_match = re.search(r'(?:^|\n)Pergunta:\s*(.+?)(?:\n\n|Resposta:|$)', text, re.DOTALL | re.IGNORECASE)
    if pergunta_match:
        question = clean_extracted_text(pergunta_match.group(1))

        if extract_qa_pair:
            resposta_match = re.search(r'Resposta:\s*(.+?)(?:\n\n|Pergunta:|$)', text, re.DOTALL | re.IGNORECASE)
            if resposta_match:
                answer = clean_extracted_text(resposta_match.group(1))
                return {"question": question, "answer": answer}
            else:
                return {"question": question, "answer": ""}
        else:
            return {"question": question}

    # Pattern 3: PERGUNTA/RESPOSTA variants (uppercase, with typos like RESPONSA)
    pergunta_match = re.search(r'(?:^|\n)PERGUNTA:\s*(.+?)(?:\n\n|RESPOSTA:|RESPONSA:|$)', text, re.DOTALL | re.IGNORECASE)
    if pergunta_match:
        question = clean_extracted_text(pergunta_match.group(1))

        if extract_qa_pair:
            resposta_match = re.search(r'(?:RESPOSTA|RESPONSA):\s*(.+?)(?:\n\n|PERGUNTA:|$)', text, re.DOTALL | re.IGNORECASE)
            if resposta_match:
                answer = clean_extracted_text(resposta_match.group(1))
                return {"question": question, "answer": answer}
            else:
                return {"question": question, "answer": ""}
        else:
            return {"question": question}

    # Handle different model formats (existing logic for tucano models)
    if '</instruction>' in text:
        # Models with instruction tags (e.g., tucano models)
        text = text.split('</instruction>')[-1].strip()
        
        # For tucano models, check if it starts with "Pergunta:" or "PERGUNTA:"
        if re.match(r'^(PERGUNTA|Pergunta):\s*', text, re.IGNORECASE):
            # Format: "Pergunta: [question]\n\nResposta: [answer]"
            pergunta_match = re.search(r'^(?:PERGUNTA|Pergunta):\s*(.*?)(?:\n+(?:RESPOSTA|Resposta):|\n*$)', text, re.DOTALL | re.IGNORECASE)
            if pergunta_match:
                question = clean_extracted_text(pergunta_match.group(1))
                
                if extract_qa_pair:
                    # Look for Resposta: and extract answer
                    resposta_match = re.search(r'\n+(?:RESPOSTA|Resposta):\s*(.*?)(?:\n\s*(?:PERGUNTA|Pergunta):|$)', text, re.DOTALL | re.IGNORECASE)
                    if resposta_match:
                        answer = clean_extracted_text(resposta_match.group(1))
                        return {"question": question, "answer": answer}
                    else:
                        return {"question": question, "answer": ""}
                else:
                    return {"question": question}
        else:
            # Format: Question directly, then "\n\nResposta: " followed by answer
            if extract_qa_pair:
                # Use regex to find Resposta: with flexible spacing (including spaces before newlines)
                # Stop answer extraction at next "Pergunta:" marker
                resposta_match = re.search(r'[\s\n]+Resposta:\s*(.*?)(?:\n+\s*Pergunta:|$)', text, re.DOTALL | re.IGNORECASE)
                if resposta_match:
                    # Everything before "Resposta:" is the question (up to first question mark if possible)
                    question_text = text[:resposta_match.start()].strip()
                    # If there's a question mark, extract only up to the first question mark
                    if '?' in question_text:
                        question = question_text.split('?')[0] + '?'
                    else:
                        question = question_text
                    question = clean_extracted_text(question)
                    
                    # Extract answer, stopping at next "Pergunta:" if present
                    answer = resposta_match.group(1).strip()
                    # Also stop at next question pattern if there's one in the answer
                    if '\n\nPergunta:' in answer:
                        answer = answer.split('\n\nPergunta:')[0].strip()
                    answer = clean_extracted_text(answer)
                    return {"question": question, "answer": answer}
            
            # If no Resposta pattern found in qa_pair mode, or not in qa_pair mode
            # Just return the text as question (up to first question mark)
            if not extract_qa_pair:
                # In non-qa_pair mode, extract question up to first question mark
                if '?' in text:
                    question = clean_extracted_text(text.split('?')[0] + '?')
                    return {"question": question}
                else:
                    question = clean_extracted_text(text)
                    return {"question": question}
    
    # Pattern 4: Direct question detection (fallback for qwen3 outputs without clear markers)
    # Look for first sentence ending with ? as question
    question_pattern = re.search(r'^([^.!]*?\?)', text.strip(), re.MULTILINE)
    if question_pattern:
        question = clean_extracted_text(question_pattern.group(1))
        
        if extract_qa_pair:
            # Take the rest as answer if there's substantial text after the question
            remaining_text = text[question_pattern.end():].strip()
            if remaining_text and len(remaining_text) > 10:  # Only if there's meaningful content
                answer = clean_extracted_text(remaining_text)
                return {"question": question, "answer": answer}
            else:
                return {"question": question, "answer": ""}
        else:
            return {"question": question}
    
    # Legacy patterns for compatibility with other models
    # First try to extract patterns starting with PERG and ending with :
    pergunta_pattern = re.search(r'PERG\w*:\s*(.*?)(?:(?:\n\s*RESP)|$)', text, re.DOTALL)
    if pergunta_pattern:
        question = clean_extracted_text(pergunta_pattern.group(1))
        
        if extract_qa_pair:
            # Look for patterns starting with RESP and ending with :
            resposta_pattern = re.search(r'RESP\w*:\s*(.*?)$', text, re.DOTALL)
            if resposta_pattern:
                answer = clean_extracted_text(resposta_pattern.group(1))
            else:
                answer = ""
            
            return {"question": question, "answer": answer}
        else:
            return {"question": question}
    
    # Try to match pattern with "Pergunta:" or "Pergunte:" (case insensitive)
    pergunta_colon_pattern = re.search(r'(?:perguntas?|pergunte):\s*(.*?)(?:(?:\n\s*respostas?:)|$)', text, re.DOTALL | re.IGNORECASE)
    if pergunta_colon_pattern:
        question = clean_extracted_text(pergunta_colon_pattern.group(1))
        
        if extract_qa_pair:
            # Look for RESPOSTA: or RESPOSTAS: pattern - capture everything after it
            resposta_pattern = re.search(r'respostas?:\s*(.*)$', text, re.DOTALL | re.IGNORECASE)
            if resposta_pattern:
                answer = clean_extracted_text(resposta_pattern.group(1))
            else:
                answer = ""
            
            return {"question": question, "answer": answer}
        else:
            return {"question": question}

    # Last resort: if we have text but no clear pattern, try to extract meaningful content
    if text.strip():
        cleaned_text = clean_extracted_text(text)
        # Try to find text up to the first question mark
        question_match = re.search(r'^(.*?\?)', cleaned_text, re.DOTALL)
        if question_match:
            question = question_match.group(1).strip()
            return {"question": question} if not extract_qa_pair else {"question": question, "answer": ""}
        else:
            # Return the cleaned text as question if no question mark found
            return {"question": cleaned_text} if not extract_qa_pair else {"question": cleaned_text, "answer": ""}

    if extract_qa_pair:
        return {"question": None, "answer": None}
    else:
        return {"question": None}

def extract_assistant_response(data, extract_qa_pair=False):
    """
    Extracts the assistant's response from either a single conversation text
    or an array of conversation texts.
    
    Handles multiple chat formats including those with 'assistant' markers
    and other common patterns.
    
    When extract_qa_pair is True, it will attempt to extract both the question
    and answer as a dictionary with 'question' and 'answer' keys.
    """

    # Handle both single strings and lists
    if isinstance(data, str):
        return extract_single_response(data, extract_qa_pair)
    elif isinstance(data, list):
        return [extract_single_response(text, extract_qa_pair) for text in data]
    else:
        raise TypeError("Input must be either a string or a list of strings")

def get_data_from_ds(row, idx=None):
    """Extract data from dataset row, handling different dataset formats"""
    
    # Handle different dataset formats
    if "abstract_translated_pt" in row:
        # Format for paulopirozelli/pira dataset
        context = row["abstract_translated_pt"]
        answer = row["answer_pt_origin"]
        reference_question = row["question_pt_origin"]
        id_qa = row.get("id_qa", idx)
    elif "story_section" in row:
        # Format for benjleite/FairytaleQA-translated-ptBR dataset
        context = row["story_section"]
        answer = row["answer"]
        reference_question = row["question"]
        # Use index as ID, fallback to story_name if needed
        id_qa = idx if idx is not None else f"{row.get('story_name', 'unknown')}_0"
    elif "context" in row:
        # Format for tiagofvb/squad2-pt-br-no-impossible-questions dataset
        context = row["context"]
        answer = row.get("answer", row.get("answers", {}).get("text", [""])[0] if isinstance(row.get("answers"), dict) else "")
        reference_question = row["question"]
        id_qa = row.get("id", idx)
    else:
        raise ValueError(f"Unknown dataset format. Available keys: {list(row.keys())}")
    
    return {
        "id": str(id_qa),
        "context": context,
        "reference_question": reference_question,
        "reference_answer": answer,
        "generated_answer": "",
    }