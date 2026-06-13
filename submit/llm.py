import pandas as pd
import asyncio
import json
import os
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# --- Configuration ---
# Adjust batch size based on machine capability
LLM_BATCH_SIZE = 150
# Using Llama 3.2 3B model
LLM_MODEL = "meta-llama/Llama-3.2-3B-Instruct"

# --- Initialize model and tokenizer globally ---
print("Loading Llama 3.2 3B model...")
tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
model = AutoModelForCausalLM.from_pretrained(
    LLM_MODEL,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None,
)
print(f"Model loaded on: {model.device if hasattr(model, 'device') else 'CPU'}")

# --- PROMPT TEMPLATE ---
PROMPT_TEMPLATE = """You are an expert e-commerce data analyst. Your task is to extract detailed, structured product information from the provided text and output it as a single, valid JSON object.

**Extraction Rules & Field Definitions:**
- Your response MUST be a single, valid JSON object. Do not add any text before or after the JSON.
- **brand**: Identify the brand name, often the first capitalized word(s) in the 'Item Name'. If not found, use "unknown".
- **product_type**: A concise, 2-3 word description of the core product (e.g., "Mango Chutney", "Butter Cookies", "Flavoring Extract").
- **primary_category**: Classify the product into one of the following: "Food & Snacks", "Beverages", "Health & Supplements", "Beauty & Personal Care", "Household Supplies", "Other".
- **pack_quantity**: An integer representing the number of items if it is a multi-pack (e.g., from "(Pack of 6)"). If it's a single item, this must be 1.
- **dietary_features**: A JSON array of strings listing all dietary characteristics mentioned (e.g., "Gluten Free", "Vegan", "NON-GMO", "Dairy-Free", "Zero Sugars"). If none, use an empty array [].
- **quality_keywords**: A JSON array of strings listing words that imply quality (e.g., "Premium", "Gourmet", "All Natural", "Authentic", "Organic"). If none, use an empty array [].
- **origin**: The country of origin, if mentioned (e.g., "Made in USA", "Product of India"). If not found, use "unknown".

**Example:**
---
**Product Information:**
```
Item Name: Rani 14-Spice Eshamaya's Mango Chutney (Indian Preserve) 10.5oz (300g) Glass Jar, Ready to eat, Vegan ~ Gluten Free, All Natural, NON-GMO
Bullet Point 1: You'll LOVE our 14-Spice Eshamaya's Mango Chutney Chutney by Rani Brand--Here's Why:
Bullet Point 2: 🥭All Natural, Non-GMO, No Preservatives, Gluten Free PREMIUM Gourmet Food Grade Chutney.
Bullet Point 5: 🥭Net Wt. 10.5oz - Authentic Product of India
```
**JSON Output:**
```json
{{
  "brand": "Rani",
  "product_type": "Mango Chutney",
  "primary_category": "Food & Snacks",
  "pack_quantity": 1,
  "dietary_features": ["Vegan", "Gluten Free", "NON-GMO"],
  "quality_keywords": ["All Natural", "Premium", "Gourmet", "Authentic"],
  "origin": "Product of India"
}}
```
---
**Now, analyze the following product information:**

**Product Information:**
```
{product_text}
```

**JSON Output:**"""

def llm_generate(prompt, max_tokens=3500):
    """Generate text using the local Llama model."""
    messages = [
        {"role": "system", "content": "You are a helpful assistant that extracts product information and returns valid JSON."},
        {"role": "user", "content": prompt}
    ]
    
    input_ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt"
    )
    
    if torch.cuda.is_available():
        input_ids = input_ids.to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=max_tokens,
            temperature=0.1,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0][input_ids.shape[-1]:], skip_special_tokens=True)
    return response

def parse_llm_response(response_text):
    """Safely parse the JSON response from the LLM."""
    try:
        # The LLM might sometimes wrap the JSON in markdown backticks
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0]
        elif "```" in response_text:
            response_text = response_text.strip("`")
        return json.loads(response_text.strip())
    except (json.JSONDecodeError, AttributeError, IndexError) as e:
        print(f"Warning: Failed to parse LLM response: {e}")
        # Return a default structure on failure to maintain schema
        return {
            'brand': 'unknown',
            'product_type': 'unknown',
            'primary_category': 'Other',
            'pack_quantity': 1,
            'dietary_features': [],
            'quality_keywords': [],
            'origin': 'unknown'
        }

async def get_llm_result_with_id(sample_id, prompt):
    """Wrapper to call the LLM and return the result along with the sample_id."""
    # Run the synchronous generation in an executor to avoid blocking
    loop = asyncio.get_event_loop()
    response_text = await loop.run_in_executor(None, llm_generate, prompt)
    return sample_id, response_text

async def process_batch(batch_df):
    """Create and run async tasks for a batch of products using standard tqdm."""
    tasks = []
    for _, row in batch_df.iterrows():
        # Add a check to ensure catalog_content is a string
        content = row['catalog_content']
        if not isinstance(content, str):
            content = ""  # Use an empty string for non-string (e.g., NaN) content

        prompt = PROMPT_TEMPLATE.format(product_text=content)
        # Create a task that includes the sample_id to keep track
        tasks.append(get_llm_result_with_id(row['sample_id'], prompt))

    parsed_results = []
    # Use asyncio.as_completed with standard tqdm to show progress as tasks finish
    for future in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Processing LLM Batch"):
        sample_id, llm_response = await future  # Await the future to get the result

        parsed_result = parse_llm_response(llm_response)
        parsed_result['sample_id'] = sample_id  # Add the ID back
        parsed_results.append(parsed_result)

    return parsed_results

def explode_feature_list(df, column_name, prefix):
    """Helper function to explode a list in a column into dummy variables."""
    # Ensure the column exists and handle non-list entries gracefully
    if column_name in df.columns:
        # Convert list to a string, then use get_dummies. Handle potential non-list items.
        s = df[column_name].apply(lambda x: ','.join(map(str, x)) if isinstance(x, list) and x else '')
        dummies = s.str.get_dummies(sep=',')
        # Rename columns to be descriptive and avoid clashes
        dummies = dummies.add_prefix(f'{prefix}_')
        df = pd.concat([df, dummies], axis=1)
        df = df.drop(column_name, axis=1)
    return df

async def main():
    """Main function to run the entire LLM feature extraction process."""
    print("Starting LLM-based feature extraction...")

    # 1. Load data
    train_df = pd.read_csv('./dataset/train.csv')
    test_df = pd.read_csv('./dataset/test.csv')
    combined_df = pd.concat([train_df, test_df], ignore_index=True)
    print(f"Loaded {len(combined_df)} total products to process.")

    # 2. Process dataframe in batches
    all_results = []
    for i in tqdm(range(0, len(combined_df), LLM_BATCH_SIZE), desc="Overall Progress"):
        batch = combined_df.iloc[i:i + LLM_BATCH_SIZE]
        batch_results = await process_batch(batch)
        all_results.extend(batch_results)

    # 3. Create and save the new features dataframe
    llm_features_df = pd.DataFrame(all_results)

    # 4. Explode list-based features into binary flag columns
    llm_features_df = explode_feature_list(llm_features_df, 'dietary_features', 'dietary')
    llm_features_df = explode_feature_list(llm_features_df, 'quality_keywords', 'quality')

    output_path = './dataset/llm_features.csv'
    llm_features_df.to_csv(output_path, index=False)
    print(f"\nLLM features extracted and saved to {output_path}")
    print("Sample of extracted features:")
    print(llm_features_df.head())

if __name__ == "__main__":
    # To avoid potential event loop issues in some environments like Jupyter
    # it's good practice to get the running loop if one exists.
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

    loop.run_until_complete(main())