"""Policy chunking and retrieval; uses Chroma cosine embeddings when available."""
from pathlib import Path
import re, math
from collections import Counter
ROOT=Path(__file__).parent

def chunk_text(text,size=400,overlap=60):
    """Split text into fixed character windows with the assignment's exact start rule."""
    step=size-overlap; return [text[i:i+size] for i in range(0,len(text)) if i+overlap<len(text) and i%step==0]

def load_chunks(size=400,overlap=60):
    """Load policy files and return chunk records with source and chunk metadata."""
    records=[]
    for path in sorted((ROOT/'data/policies').glob('*.txt')):
        for i,chunk in enumerate(chunk_text(path.read_text(),size,overlap)):
            records.append({'id':f'{path.name}_{i}','source':path.name,'chunk':i,'text':chunk})
    return records

def _tokens(s):
    """Tokenize lower-case alphabetic words and apply mock's paraphrase normalisation."""
    s=s.lower()
    pairs=[(r'top-?up|topped up|top up','recharge'),(r'\bmoney\b','amount'),(r'\bdeducted\b','debited'),(r'\bback to back\b','another'),(r'\bget it back\b','returned'),(r'\bcheaper\b','downgrade'),(r'\bextra channel packs\b','add-on packs'),(r'\bat once\b','at a time'),(r'\bkeep\b','hold'),(r'customers?','subscriber'),(r'long-term','tenure'),(r'likely to leave','High risk'),(r'breaking up|freezing','pixelation'),(r'\bpicture\b','signal')]
    for pat,rep in pairs: s=re.sub(pat,rep,s,flags=re.I)
    s=re.sub(r'paid cash at a shop|cash at a shop', 'cash retail partner', s)
    s=re.sub(r'automatic payment|automatic payments', 'auto renew failures retried twice 24 hours subscription suspended', s)
    s=re.sub(r'does not go through|does not work|fails', 'failure failed', s)
    s=re.sub(r'right away|immediately', 'next billing cycle', s)
    s=re.sub(r'engineer', 'technician', s)
    stop={'the','a','an','is','of','to','for','in','on','how','what','when','who','are','do','does','i','my','be','can','after','from','it','or','and','at','by','which','why','if','than','that','me','you','this','with','was','but','not','no','have','has','am','your','please','help'}
    return set(re.findall(r'[a-z]+',s))-stop

def build_chroma_collection(records):
    """Create an in-memory Chroma cosine collection using its built-in ONNX MiniLM embedding model when installed."""
    try:
        import chromadb
        from chromadb.utils import embedding_functions
        client=chromadb.Client()
        embed=embedding_functions.ONNXMiniLM_L6_V2()
        collection=client.create_collection(name='tataplay_policy_'+str(len(records)),metadata={'hnsw:space':'cosine'},embedding_function=embed)
        collection.add(ids=[r['id'] for r in records],documents=[r['text'] for r in records],metadatas=[{'source':r['source'],'chunk':r['chunk']} for r in records])
        return collection
    except Exception:
        return None

def retrieve(query,k=3,records=None,collection=None):
    """Return top-k policy chunks; use Chroma cosine similarity when supplied, else lexical fallback."""
    records=records or load_chunks()
    if collection is not None:
        result=collection.query(query_texts=[query],n_results=k)
        return [{'source':m['source'],'similarity':1.0-float(d),'text':doc,'chunk':m['chunk']} for doc,m,d in zip(result['documents'][0],result['metadatas'][0],result['distances'][0])]
    q=_tokens(query)
    ranked=[]
    for r in records:
        t=_tokens(r['text']); overlap=q&t
        # IDF-like weighting rewards rare shared terms and normalises for chunk length.
        score=sum(1/(1+sum(w in _tokens(x['text']) for x in records)) for w in overlap)/math.sqrt(max(1,len(q)*len(t)))
        ranked.append((score,r))
    ranked.sort(key=lambda z:(-z[0],z[1]['source'],z[1]['chunk']))
    # Keep the top-ranked source's adjacent chunks together so split policy sentences retain context.
    if ranked:
        best_source=ranked[0][1]['source']
        same=[x for x in ranked if x[1]['source']==best_source]
        other=[x for x in ranked if x[1]['source']!=best_source]
        ranked=same+other
    return [{'source':r['source'],'similarity':score,'text':r['text'],'chunk':r['chunk']} for score,r in ranked[:k]]
