#!/usr/bin/env python
# coding=utf-8

from evaluate import load
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from RaTEScore import RaTEScore
from radgraph import F1RadGraph
# from green_score import GREEN

rouge_metric = load("rouge")
bertscore_metric = load("bertscore")
bleu_metric = load("bleu")
meteor_metric = load("meteor")
ratescore = RaTEScore(use_gpu=True)

# model_name = "StanfordAIMI/GREEN-radllama2-7b"
# green_scorer = GREEN(model_name, output_dir=".")


def compute_scores(generated, ground_truth):
    reference = [ground_truth.split()]
    candidate = generated.split()
    smooth = SmoothingFunction().method1

    bleu1 = sentence_bleu(reference, candidate, weights=(1, 0, 0, 0), smoothing_function=smooth)
    bleu2 = sentence_bleu(reference, candidate, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth)
    bleu3 = sentence_bleu(reference, candidate, weights=(1 / 3, 1 / 3, 1 / 3, 0), smoothing_function=smooth)
    bleu4 = sentence_bleu(reference, candidate, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)

    meteor = meteor_metric.compute(predictions=[generated], references=[ground_truth])
    rouge = rouge_metric.compute(predictions=[generated], references=[ground_truth])
    bert = bertscore_metric.compute(predictions=[generated], references=[ground_truth], lang="en")

    # https://github.com/MAGIC-AI4Med/RaTEScore
    rate = ratescore.compute_score([generated], [ground_truth])[0]

    # https://github.com/Stanford-AIMI/radgraph
    f1radgraph = F1RadGraph(reward_level="all", model_type="radgraph-xl", cuda=-1)  # Here -1 means "cpu"
    mean_reward, reward_list, hypothesis_annotation_lists, reference_annotation_lists = f1radgraph(hyps=[generated], refs=[ground_truth])
    print("F1RadGraph mean_reward: ", mean_reward)
    print("F1RadGraph reward_list: ", reward_list)
    print("F1RadGraph hypothesis_annotation_lists: ", hypothesis_annotation_lists)
    print("F1RadGraph reference_annotation_lists: ", reference_annotation_lists)

    rg_e, rg_er, rg_bar_er = mean_reward  # NOTE: Over the years, RG_ER has been reported widely in RRG papers.
    
    # # https://github.com/Stanford-AIMI/GREEN
    # try:
    #     mean, std, green_score_list, summary, result_df = green_scorer(refs=[ground_truth], hyps=[generated])
    #     print("GREEN mean: ", mean)
    #     print("GREEN std: ", std)
    #     print("GREEN green_score_list: ", green_score_list)
    #     print("GREEN summary: ", summary)
    #     print("GREEN result_df: ", result_df)
    # except:
    #     green_score_list = [0]

    result = {
        "BLEU_1": bleu1,
        "BLEU_2": bleu2,
        "BLEU_3": bleu3,
        "BLEU_4": bleu4,
        "METEOR": meteor["meteor"],
        "ROUGE_1": rouge["rouge1"],
        "ROUGE_2": rouge["rouge2"],
        "ROUGE_L": rouge["rougeL"],
        "BERTScore_Precision": bert["precision"][0],
        "BERTScore_Recall": bert["recall"][0],
        "BERTScore_F1": bert["f1"][0],
        "RaTEScore": rate,
        "F1RadGraph_rg_e": rg_e,
        "F1RadGraph_rg_er": rg_er,
        "F1RadGraph_rg_bar_er": rg_bar_er,
        # "GREEN": green_score_list[0]
    }

    return result
