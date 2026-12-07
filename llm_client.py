"""Reliable offline-first client for the supplied mock chat-completion service."""
import os,time
import mock_llm
BASE_DELAY=0.05
RECOVERED_RATE_LIMITS=0

def call_llm(messages, temperature=0.0, max_tokens=300):
    """Call the offline mock by default; retry 429 up to three times and optionally support a live endpoint."""
    global RECOVERED_RATE_LIMITS
    live=os.getenv('LLM_MODE','mock').lower()=='live'
    headers={'Content-Type':'application/json','Authorization':'Bearer '+(os.getenv('OPENROUTER_API_KEY','offline-capstone-token') if not live else os.getenv('OPENROUTER_API_KEY',''))}
    payload={'model':'openai/gpt-4o-mini','messages':messages,'temperature':temperature,'max_tokens':max_tokens}
    url=os.getenv('LLM_URL','https://openrouter.ai/api/v1/chat/completions') if live else mock_llm.URL
    for n in range(4):
        if live:
            import requests
            response=requests.post(url,headers=headers,json=payload,timeout=60)
        else:
            response=mock_llm.post(url,headers=headers,json=payload)
        if response.status_code==200:
            body=response.json(); choice=body['choices'][0]
            if choice.get('finish_reason')=='length': print('WARNING: model response truncated (finish_reason=length)')
            return choice['message']['content']
        if response.status_code==429 and n<3:
            RECOVERED_RATE_LIMITS+=1; time.sleep(BASE_DELAY*(2**n)); continue
        raise RuntimeError(f'LLM request failed with HTTP {response.status_code}: {response.text}')
    raise RuntimeError('LLM request failed after three retries')
