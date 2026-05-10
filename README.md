# Fairness in Text Moderation: Reddit Comment Suppression
This project analyzes fairness in Reddit comment moderation by comparing political and non-political comments. We examine removal rates, toxicity scores, proxy false positive rates, high-toxicity removal behavior, subreddit-level toxicity patterns, BERT-based political classification, and linguistic features such as profanity and identity-related terms.
## Team Members
- Prinaya Choubey
- Abhishek Nagare
- Satyam Sinha
## Requirements
Python 3.11 or greater is recommended.
Install dependencies with the following command in the terminal:
- pip install -r requirements.txt
## How to run the project

Run the project in the following order: 
1. python3.11 tester_step1.py
2. python3.11 load_pushshift_step1.py
3. python3.11 prepare_kaggle_for_fairness_step1.py
4. python3.11 score_toxicity_step2.py 
5. python3.11 analyze_reddit_fairness_step2.py 
6. python3.11 analyze_toxicity_step3.py
7. python3.11 analyze_false_positives_step4.py
8. python3.11 analyze_high_toxicity_step4.py
9. python3.11 save_qualitative_examples_step5.py
10. python3.11 make_core_plots_step6.py 
11. python3.11 score_pushshift_toxicity_step7.py
12. python3.11 analyze_pushshift_subreddits_step7.py
13. python3.11 prepare_bert_political_training_step8.py 
14. python3.11 train_political_bert_step8.py  
15. python3.11 apply_political_bert_step8.py 
16. python3.11 analyze_linguistic_features_step9.py


