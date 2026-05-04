import csv
import sys
import os
import time
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from chain import ask

def main():
    input_file = os.path.join('documents', 'eval_set_wk10.csv')
    output_file = os.path.join('documents', 'eval_raw.csv')
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        questions = list(reader)
    results = []
    for row in questions:
        print(f"Processing Q{row['question_id']}: {row['query']}")
        try:
            res = ask(row['query'])
            time.sleep(2)
        except Exception as e:
            print(f"Error on Q{row['question_id']}: {e}")
            res = {'answer': f'Error: {e}', 'sources': [], 'chunk_ids': []}
        row['answer'] = res['answer']
        row['sources'] = ' | '.join(res['sources'])
        row['chunk_ids'] = ' | '.join(res['chunk_ids'])
        results.append(row)
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['question_id', 'type', 'query', 'answer', 'sources', 'chunk_ids'])
        writer.writeheader()
        writer.writerows(results)
    print(f'Saved raw eval results to {output_file}')
if __name__ == '__main__':
    main()
