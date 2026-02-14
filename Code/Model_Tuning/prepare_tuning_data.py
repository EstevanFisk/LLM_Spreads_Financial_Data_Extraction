import json
import os
import glob

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MARKDOWN_DIR = os.path.join(BASE_DIR, 'data', 'processed', 'train_markdown')
JSON_DIR = os.path.join(BASE_DIR, 'data', 'gold_drafts')
OUTPUT_FILE = os.path.join(BASE_DIR, 'tuning_data.jsonl')

def main():
    json_files = glob.glob(os.path.join(JSON_DIR, '*.json'))
    entries = []

    print(f"Found {len(json_files)} JSON files in {JSON_DIR}")

    for json_path in json_files:
        filename = os.path.basename(json_path)
        # Expected format: {markdown_basename}_{year}.json
        # We start from the right to find the year separation
        try:
            # We assume the last underscore separates the year
            if '_' in filename:
                basename_part, year_part = filename.rsplit('_', 1)
                year = year_part.replace('.json', '')
                
                # Check for the Markdown file
                markdown_filename = f"{basename_part}.md"
                markdown_path = os.path.join(MARKDOWN_DIR, markdown_filename)
                
                if not os.path.exists(markdown_path):
                    print(f"WARNING: Markdown file not found for {filename} -> {markdown_path}")
                    # Try fuzzy matching or specific overrides if needed?
                    # For now, strict matching based on our naming convention
                    continue

                with open(markdown_path, 'r', encoding='utf-8') as f:
                    markdown_content = f.read()

                with open(json_path, 'r', encoding='utf-8') as f:
                    json_content = json.load(f)
                    # Use json.dumps to get the string representation
                    json_str = json.dumps(json_content, indent=4)

                # Construct the prompt based on user requirements:
                # 5. Include a System Instruction in the user part: 'You are a financial spreading expert. Extract only the requested year.'
                # 4. "parts" section in user role be the prompt + the markdown file text
                
                prompt_text = f"You are a financial spreading expert. Extract only the requested year.\n\nRequest: Extract the financial data for the year {year}.\n\nDocument:\n{markdown_content}"

                # Construct the Gemini SFT entry
                entry = {
                    "contents": [
                        {
                            "role": "user",
                            "parts": [
                                {"text": prompt_text}
                            ]
                        },
                        {
                            "role": "model",
                            "parts": [
                                {"text": json_str}
                            ]
                        }
                    ]
                }
                entries.append(entry)
            else:
                 print(f"Skipping file with unexpected name format: {filename}")

        except Exception as e:
            print(f"Error processing {filename}: {e}")

    # Write to JSONL
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for entry in entries:
            f.write(json.dumps(entry) + '\n')

    print(f"Successfully generated {len(entries)} entries in {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
