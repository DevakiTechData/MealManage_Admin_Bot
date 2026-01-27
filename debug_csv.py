import csv
import os

path = "bot/backend/knowledge/MealSchool.csv"

def debug_read():
    if not os.path.exists(path):
        print(f"File not found: {path}")
        return

    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        print(f"Fields: {reader.fieldnames}")
        print("-" * 20)
        count = 0
        for i, row in enumerate(reader):
            if i < 5:
                print(f"Row {i}: schoolId={row.get('schoolId')}, schoolName={row.get('schoolName')}")
            
            if row.get('schoolId') and '}' in row.get('schoolId'):
                print(f"Found weird row {i}: {row}")
                break
            count += 1
            if count > 100: 
                break

if __name__ == "__main__":
    debug_read()
