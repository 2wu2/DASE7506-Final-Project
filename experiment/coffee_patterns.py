"""Static diagnostics of saved text, never executed and never model feedback."""
import ast
from collections import Counter
import csv
import json
from pathlib import Path
import re
from .io import read_jsonl


def save(output):
    rows=[]
    for method in ['structured','ported_optiguide_restricted']:
        for model in ['base','round3']:
            name=f'{method}_{model}'
            original=read_jsonl(Path('results/external_coffee_v1')/name/'predictions.jsonl')
            for policy in ['first','final']:
                counts=Counter()
                for row in original:
                    raw=row[policy]['raw']
                    if method=='structured':
                        try:
                            value=json.loads(raw)
                            if isinstance(value,dict) and 'op' in value:counts['valid_json_bare_operation']+=1
                        except json.JSONDecodeError:counts['invalid_json_syntax']+=1
                        continue
                    blocks=list(re.finditer(r'```(?:python|py)?[ \t]*\r?\n(.*?)```',raw,re.DOTALL|re.IGNORECASE))
                    text=blocks[0].group(1) if len(blocks)==1 else raw
                    try:tree=ast.parse(text)
                    except SyntaxError:
                        counts['python_syntax_error_even_after_single_block_extraction']+=1;continue
                    nodes=list(ast.walk(tree))
                    flags={
                        'augmented_assignment':any(isinstance(n,ast.AugAssign) for n in nodes),
                        'explicit_solver_call':any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='solve' for n in nodes),
                        'print_call':any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='print' for n in nodes),
                        'import_statement':any(isinstance(n,(ast.Import,ast.ImportFrom)) for n in nodes),
                        'function_definition':any(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) for n in nodes)}
                    for key,value in flags.items():counts[key]+=int(value)
                for feature,n in sorted(counts.items()):rows.append({'run':name,'saved_attempt':policy,'feature':feature,'n':n,'denominator':273})
    with Path(output).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


if __name__=='__main__':save('results/external_coffee_replay_v2/raw_output_patterns.csv')
