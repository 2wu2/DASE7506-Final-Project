"""Bounded tool-using controller; archived LLM response replay, not new inference."""
import json
from pathlib import Path
from .event_tool import decode, feedback
from .planning import compile_patch,solve,check_plan
from .io import read_jsonl,write_json,write_jsonl

def run(initial,notice,responses):
    # Deliberately accept no reference labels or event_facts.
    case={'initial':initial,'notice':notice}; log=[]
    for i,raw in enumerate(responses[:2]):
        log.append({'action':'extract_events' if i==0 else 'repair_events','response':raw})
        error=feedback(case,raw,'calculator')
        log.append({'action':'compile_events','error':error})
        if error:
            if i==0 and len(responses)>1:continue
            return {'state':'abstain','trace':log,'patch':None}
        patch,_=decode(case,raw,'calculator')
        if patch['status']=='clarify':return {'state':'ask_user','trace':log,'patch':patch}
        updated=compile_patch(initial,patch);solution=solve(updated)
        log.append({'action':'solve_recovery','success':solution['success']})
        if not solution['success']:return {'state':'abstain','trace':log,'patch':patch}
        replay=check_plan(updated,solution['plan'])
        log.append({'action':'verify_plan','observation':replay})
        return {'state':'propose_plan' if replay['feasible'] else 'abstain','patch':patch,'trace':log,'objective':solution['objective']}
    return {'state':'abstain','trace':log,'patch':None}

def main():
    from .evaluation import normalized
    out=Path('results/agent_v1');rows=[]
    for style in ['canonical','paraphrase']:
        cases=read_jsonl(f'data/transfer_wording_v1/{style}.jsonl')
        preds=read_jsonl(f'results/transfer_audit_v1/wording_paired_{style}/predictions.jsonl')
        assert len(cases)==len(preds)
        for c,p in zip(cases,preds):
            assert c['id']==p['id']
            a=run(c['initial'],c['notice'],[x['raw'] for x in p['attempts']])
            # Offline assessment only, outside controller.
            a.update(id=c['id'],style=style,correct=a['patch'] is not None and normalized(a['patch'])==normalized(c['reference']))
            rows.append(a)
    write_jsonl(out/'traces.jsonl',rows)
    summary={'mode':'archived_response_replay','new_llm_calls':0,'n':len(rows),'correct':sum(x['correct'] for x in rows),'states':{s:sum(x['state']==s for x in rows) for s in sorted({x['state'] for x in rows})},'per_style':{s:sum(x['correct'] for x in rows if x['style']==s) for s in ['canonical','paraphrase']},'semantic_verification_claimed':False}
    write_json(out/'summary.json',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
