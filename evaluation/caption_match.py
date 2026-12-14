"""Frozen, auditable caption target matching; no paid judge or substring hits."""
import re
from functools import lru_cache
from .registry import ASSETS, read

@lru_cache(maxsize=1)
def resources():
    import nltk
    nltk.data.path.insert(0,str(ASSETS/'nltk_data'))
    from nltk.stem import WordNetLemmatizer
    return read(ASSETS/'class_aliases.json')['classes'],WordNetLemmatizer()

def tokens(text):
    _,lem=resources()
    return [lem.lemmatize(x,'n') for x in re.findall(r"[a-z0-9]+",text.lower())]

@lru_cache(maxsize=1)
def alias_owners():
    owners={}
    for c in resources()[0]:
        for a in c['aliases']:owners.setdefault(tuple(tokens(a)),set()).add(c['id'])
    return owners

def match(caption,target):
    words=tokens(caption)
    findings=[]
    for alias in resources()[0][int(target)]['aliases']:
        needle=tokens(alias)
        for i in range(len(words)-len(needle)+1):
            if words[i:i+len(needle)]!=needle:continue
            # Conservative clause-local cue handling, retained for manual audit.
            context=words[max(0,i-7):i]
            if 'but' in context:context=context[context.index('but')+1:]
            reject=any(w in context for w in ['no','not','without','neither','nor','absent','missing','unlike','possibly','perhaps','maybe','might','could','resemble','resembles','resembling','like'])
            reject=reject or words[i+len(needle):i+len(needle)+1]==['shaped']
            ambiguous=len(alias_owners()[tuple(needle)])>1
            findings.append(dict(alias=alias,start_token=i,negated_or_uncertain=reject,ambiguous=ambiguous))
    # Empty or uncertain/mere-resemblance mentions cannot establish depicted presence.
    return dict(success=any(not f['negated_or_uncertain'] and not f['ambiguous'] for f in findings),
        possible_success=any(not f['negated_or_uncertain'] for f in findings),matches=findings,
        requires_manual_review=any(f['ambiguous'] or f['negated_or_uncertain'] for f in findings))
