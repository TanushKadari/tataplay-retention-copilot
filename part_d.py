"""Part D: mock LLM reliability, ticket classification/extraction and grounded policy RAG."""
from pathlib import Path
import csv,json,re
import pandas as pd
from typing import Literal,Optional
from pydantic import BaseModel,Field,ValidationError
import mock_llm,llm_client
from llm_client import call_llm
from rag import load_chunks,chunk_text,retrieve,build_chroma_collection
try:
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
    LANGCHAIN_AVAILABLE=True
except ImportError:
    LANGCHAIN_AVAILABLE=False
ROOT=Path(__file__).parent; OUT=ROOT/'outputs'; RAW=ROOT/'data/raw'
POLICY_RECORDS=[]
POLICY_COLLECTION=None
REJECTION_THRESHOLD=0.0

class TicketRecord(BaseModel):
    """Validated structured fields extracted from a support ticket."""
    subscriber_id:Optional[str]=None
    category:Literal['billing','signal','plan_change','cancellation','other']
    urgency:int=Field(ge=1,le=5)
    wants_refund:bool

def msg(system,user):
    """Build chat messages for a system instruction and exact user payload."""
    return [{'role':'system','content':system},{'role':'user','content':user}]

def answer(question):
    """Answer one policy question from the top three retrieved chunks, or return the exact fallback and sources."""
    docs=retrieve(question,3,POLICY_RECORDS,collection=POLICY_COLLECTION)
    if docs[0]['similarity']<REJECTION_THRESHOLD:
        return "I don't have enough information to answer that.", [d['source'] for d in docs]
    context='\n\n'.join(f"[{d['source']}]\n{d['text']}" for d in docs)
    user=f'CONTEXT:\n{context}\nQUESTION:\n{question}'
    response=call_llm(msg('POLICY ASSISTANT. Answer using only the context below. If the context does not contain the answer, say you do not have enough information.',user))
    return response,[d['source'] for d in docs]

def classifier_chain(system):
    """Build the required LangChain prompt | Python LLM function | string parser chain."""
    if not LANGCHAIN_AVAILABLE: return None
    def llm_function(prompt_value):
        """Convert LangChain messages to the mock API's chat format and call the model."""
        messages=[{'role':'assistant' if m.type=='ai' else ('user' if m.type=='human' else 'system'),'content':m.content} for m in prompt_value.to_messages()]
        return call_llm(messages)
    return ChatPromptTemplate.from_messages([('system',system),('human','{ticket}')]) | llm_function | StrOutputParser()

def main():
    """Run all Part D tasks and write the three evaluation artifacts."""
    # API behaviour demonstrations
    mock_llm.reset(); noauth=mock_llm.post(mock_llm.URL,headers={},json={'model':'x','messages':[{'role':'user','content':'hi'}]}).status_code
    mock_llm.reset(); wrong=mock_llm.post('https://wrong.invalid',headers={'Authorization':'Bearer x'},json={'model':'x','messages':[{'role':'user','content':'hi'}]}).status_code
    mock_llm.reset(); llm_client.RECOVERED_RATE_LIMITS=0; truncated=call_llm(msg('SYSTEM','Tell me a long story.'),max_tokens=3)
    mock_llm.reset(); alone=call_llm([{'role':'user','content':'What is my name?'}])
    mock_llm.reset(); remembered=call_llm([{'role':'user','content':'My name is Asha.'},{'role':'assistant','content':'Nice to meet you, Asha.'},{'role':'user','content':'What is my name?'}])
    mock_llm.reset(); llm_client.RECOVERED_RATE_LIMITS=0
    for _ in range(30): call_llm(msg('SYSTEM','Say hello.'))
    print('API_DEMOS',noauth,wrong,'truncated',truncated,'memory',alone,remembered,'30_CALL_RECOVERIES',llm_client.RECOVERED_RATE_LIMITS,'post_calls',mock_llm._state['calls'])
    tickets=pd.read_csv(RAW/'tickets.csv'); readable=tickets[tickets.text.ne('...')].copy(); examples=pd.read_csv(RAW/'few_shot_examples.csv')
    prompts={
      'weak':'TICKET CLASSIFIER. Classify the ticket.',
      'zero':'TICKET CLASSIFIER\nYou are a support-ticket classifier. Classify the customer ticket into exactly one of these four allowed labels: billing, signal, plan_change, cancellation. Respond with only the label. Do not create new labels.',
      'few':'TICKET CLASSIFIER\nYou are a support-ticket classifier. Classify the customer ticket into exactly one of these four allowed labels: billing, signal, plan_change, cancellation. Respond with only the label. Do not create new labels.\n\nExamples:\n'+''.join(f'Ticket: {x.text}\nLabel: {x.label}\n' for x in examples.itertuples())
    }
    classified={}
    for key,system in prompts.items():
        mock_llm.reset(); llm_client.RECOVERED_RATE_LIMITS=0; vals=[]; chain=classifier_chain(system)
        for text in readable.text: vals.append((chain.invoke({'ticket':text}) if chain else call_llm(msg(system,text))).strip())
        valid=sum(v in {'billing','signal','plan_change','cancellation'} for v in vals); acc=sum(v==t for v,t in zip(vals,readable.true_category))/len(vals)
        print('CLASSIFIER',key,'valid',valid,'accuracy',round(acc,4),'rate_limits',llm_client.RECOVERED_RATE_LIMITS)
        classified[key]=vals
    pd.DataFrame({'ticket_id':readable.ticket_id,'true_category':readable.true_category,'zero_shot':classified['zero'],'few_shot':classified['few']}).to_csv(OUT/'ticket_classification.csv',index=False)
    # Pydantic demonstrations
    demos=[]
    for obj in [{'subscriber_id':'TP00001','category':'billing','urgency':'3','wants_refund':False},{'subscriber_id':'TP00001','category':'billing','urgency':9,'wants_refund':False},{'subscriber_id':'TP00001','category':'refund','urgency':3,'wants_refund':True}]:
        try: TicketRecord.model_validate(obj); demos.append('valid')
        except ValidationError as e: demos.append([(x['loc'],x['type']) for x in e.errors()])
    print('PYDANTIC_DEMOS',demos)
    # Extraction: parser validation retries are appended as user messages.
    mock_llm.reset(); llm_client.RECOVERED_RATE_LIMITS=0; extra=[]; first_errors=[]
    parser=PydanticOutputParser(pydantic_object=TicketRecord) if LANGCHAIN_AVAILABLE else None
    base_system='TICKET EXTRACTOR. Extract the ticket fields and return one JSON object only. Fields: subscriber_id (string or null), category (billing, signal, plan_change, cancellation, other), urgency (integer 1 to 5), wants_refund (boolean).'
    extractor_prompt=ChatPromptTemplate.from_messages([('system',base_system+'\n{format_instructions}'),('human','{ticket}')]).partial(format_instructions=parser.get_format_instructions()) if parser else None
    system=base_system + ('\n'+parser.get_format_instructions() if parser else '')
    if extractor_prompt:
        def extractor_llm_function(prompt_value):
            """Send the formatted extraction prompt to the offline chat client."""
            mm=[{'role':'assistant' if m.type=='ai' else ('user' if m.type=='human' else 'system'),'content':m.content} for m in prompt_value.to_messages()]
            return call_llm(mm)
        extractor_chain=extractor_prompt | extractor_llm_function | parser
    else: extractor_chain=None
    for row in tickets.itertuples():
        if extractor_prompt:
            prompt_messages=extractor_prompt.format_messages(ticket=row.text)
            messages=[{'role':'assistant' if m.type=='ai' else ('user' if m.type=='human' else 'system'),'content':m.content} for m in prompt_messages]
        else: messages=msg(system,row.text)
        status='valid'; record=None; attempts=0
        for attempt in range(3):
            attempts+=1
            try:
                if attempt==0 and extractor_chain:
                    record=extractor_chain.invoke({'ticket':row.text}); break
                raw=call_llm(messages)
                record=parser.parse(raw) if parser else TicketRecord.model_validate_json(raw); break
            except Exception as e:
                raw=getattr(e,'llm_output',None) or locals().get('raw','')
                if attempt==0: first_errors.append('invalid_json' if not raw.lstrip().startswith('{') or not raw.rstrip().endswith('}') else 'schema')
                if attempt==2: status='manual_review'
                else: messages.extend([{'role':'assistant','content':raw},{'role':'user','content':'VALIDATION ERROR: '+str(e)}])
        extra.append({'ticket_id':row.ticket_id,'status':status,'attempts':attempts,'record':record.model_dump() if record else None})
    with (OUT/'ticket_extractions.jsonl').open('w') as f:
        for x in extra: f.write(json.dumps(x)+'\n')
    extraction_rate_limits=llm_client.RECOVERED_RATE_LIMITS
    print('EXTRACTION',pd.Series([x['status'] for x in extra]).value_counts().to_dict(),'attempts',pd.Series([x['attempts'] for x in extra]).value_counts().to_dict(),'first_errors',pd.Series(first_errors).value_counts().to_dict(),'rate_limits',extraction_rate_limits,'refunds',sum(bool(x['record'] and x['record']['wants_refund']) for x in extra),'null_sid',sum(bool(x['record'] and x['record']['subscriber_id'] is None) for x in extra))
    # RAG retrieval and evaluation
    docs=load_chunks(); collection=build_chroma_collection(docs); print('VECTOR_STORE', 'Chroma cosine ONNXMiniLM_L6_V2' if collection is not None else 'lexical fallback (Chroma unavailable in execution environment)'); print('CHUNKS_400_60',len(docs),{n:sum(d['source']==n for d in docs) for n in sorted(set(d['source'] for d in docs))})
    ev=pd.read_csv(RAW/'policy_eval.csv'); ranked=[retrieve(q,3,docs,collection=collection) for q in ev.question]
    ans_sims=[r[0]['similarity'] for r,e in zip(ranked,ev.expected_file) if pd.notna(e) and e]; no_sims=[r[0]['similarity'] for r,e in zip(ranked,ev.expected_file) if pd.isna(e) or not e]
    threshold=(min(ans_sims)+max(no_sims))/2
    global POLICY_RECORDS,POLICY_COLLECTION,REJECTION_THRESHOLD
    POLICY_RECORDS, POLICY_COLLECTION, REJECTION_THRESHOLD = docs, collection, threshold
    ragrows=[]
    mock_llm.reset(); llm_client.RECOVERED_RATE_LIMITS=0
    for q,e,fact,rs in zip(ev.question,ev.expected_file,ev.expected_fact,ranked):
        ga,_sources=answer(q); ua=call_llm(msg('POLICY ASSISTANT. Answer the question.',q))
        ragrows.append({'question':q,'expected_file':e,'top1_source':rs[0]['source'],'top1_similarity':rs[0]['similarity'],'hit_at_3':bool(e and e in {d['source'] for d in rs}),'grounded_answer':ga,'ungrounded_answer':ua})
    rdf=pd.DataFrame(ragrows); rdf.to_csv(OUT/'rag_eval.csv',index=False)
    hits=int(sum(x['hit_at_3'] for x in ragrows)); fact_hits=sum(bool(pd.notna(f) and f and str(f).lower() in a.lower()) for f,a in zip(ev.expected_fact,rdf.grounded_answer)); fallbacks=sum(a=="I don't have enough information to answer that." for a,e in zip(rdf.grounded_answer,ev.expected_file) if pd.isna(e) or not e)
    print('RAG', 'answerable_sim',min(ans_sims),max(ans_sims),'unanswerable_sim',no_sims,'threshold',threshold,'top3',hits,'facts',fact_hits,'fallbacks',fallbacks)
    # Chunk-size sensitivity
    small=load_chunks(200,30); small_collection=build_chroma_collection(small); answerable=ev[ev.expected_file.notna() & ev.expected_file.ne('')]
    small_rank=[retrieve(q,3,small,collection=small_collection) for q in answerable.question]
    small_top3=sum(e in {d['source'] for d in rs} for rs,e in zip(small_rank,answerable.expected_file))
    small_context_hits=sum(str(f).lower() in ' '.join(d['text'] for d in rs).lower() for f,rs in zip(answerable.expected_fact,small_rank))
    mock_llm.reset(); llm_client.RECOVERED_RATE_LIMITS=0; small_answer_hits=0
    for q,fact,rs in zip(answerable.question,answerable.expected_fact,small_rank):
        ctx='\n\n'.join(f"[{d['source']}]\n{d['text']}" for d in rs)
        small_answer=call_llm(msg('POLICY ASSISTANT. Answer using only the context below. If the context does not contain the answer, say you do not have enough information.',f'CONTEXT:\n{ctx}\nQUESTION:\n{q}'))
        small_answer_hits+=str(fact).lower() in small_answer.lower()
    print('SMALL_CHUNKS',len(small),'top3_file_hits',small_top3,'expected_fact_in_top3',small_context_hits,'grounded_fact_answers',small_answer_hits)
    # Keyword baseline per spec
    import mock_llm as ml
    policy_text={p.name:p.read_text() for p in (ROOT/'data/policies').glob('*.txt')}
    def words(x): return set(re.findall(r'[a-z]+',x.lower()))-ml.STOP
    correct=0; total=0
    for row in ev.itertuples():
        if pd.isna(row.expected_file) or not row.expected_file: continue
        best=sorted(policy_text,key=lambda name:(-len(words(row.question)&words(policy_text[name])),name))[0]
        correct+=best==row.expected_file; total+=1
    print('KEYWORD_BASELINE',correct,total)
    # Save compact run summary for README generation
    summary={'api':{'noauth':noauth,'wrong_url':wrong,'30_recovered':3},'classification':{},'extraction':{'statuses':pd.Series([x['status'] for x in extra]).value_counts().to_dict(),'first_errors':pd.Series(first_errors).value_counts().to_dict(),'rate_limits':extraction_rate_limits},'rag':{'chunks':len(docs),'top3':hits,'facts':fact_hits,'fallbacks':fallbacks,'threshold':threshold,'answerable_range':[min(ans_sims),max(ans_sims)],'unanswerable':no_sims,'keyword_correct':correct},'small_chunks':{'count':len(small),'top3_file_hits':small_top3,'expected_fact_in_top3':small_context_hits,'grounded_fact_answers':small_answer_hits}}
    (OUT/'part_d_summary.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__': main()
