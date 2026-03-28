#!/usr/bin/env python3
"""tf_idf - TF-IDF computation and document ranking."""
import sys,math,re
from collections import Counter
def tokenize(text):return re.findall(r"\w+",text.lower())
def tf(doc):words=tokenize(doc);c=Counter(words);return{w:n/len(words) for w,n in c.items()}
def idf(docs):
    n=len(docs);df=Counter()
    for d in docs:df.update(set(tokenize(d)))
    return{w:math.log(n/(1+c)) for w,c in df.items()}
def tfidf(docs):
    idf_scores=idf(docs);result=[]
    for d in docs:
        tf_scores=tf(d);result.append({w:tf_scores[w]*idf_scores.get(w,0) for w in tf_scores})
    return result
def search(query,docs):
    scores=tfidf(docs);qt=set(tokenize(query));results=[]
    for i,s in enumerate(scores):
        score=sum(s.get(w,0) for w in qt);results.append((i,score))
    return sorted(results,key=lambda x:-x[1])
if __name__=="__main__":
    docs=["the cat sat on the mat","the dog played in the park","cats and dogs are friends","the mat was on the floor"]
    query=sys.argv[1] if len(sys.argv)>1 else "cat mat"
    for i,score in search(query,docs):
        if score>0:print(f"  [{score:.4f}] Doc {i}: {docs[i]}")
