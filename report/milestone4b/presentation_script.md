# Group Omega M4b presentation script

About 5 minutes, 9 slides. Lines in [brackets] are actions, not words to say.

## Aniket (0:00 to 0:40, slides 1 and 2)

Hi, we're Group Omega. I'm Aniket, and with me are Ethan, Lianyu, Shilin and Sophiya.

[next slide]

Our problem in one sentence: given the text of an Amazon food review, predict whether the reviewer was negative, neutral or positive.

The labels come from the stars. One and two stars are negative, three is neutral, four and five are positive. The model never sees the stars. It only gets the words.

We picked this problem because sellers get far more written feedback than anyone can read, and most of it, like comments and support emails, has no star rating. A model that reads the text can sort that feedback, so a seller sees the complaints first. Sophiya will show you the data.

## Sophiya (0:35 to 1:05, slide 3)

We took a random sample of 50,000 reviews from the Amazon Fine Food dataset. After we removed repeated reviews we had 46,344.

The classes are very uneven. 78% of the reviews are positive and only 7% are neutral. A model that says "positive" every single time gets 78% accuracy without learning anything.

So we rank our models by macro-F1, which counts each class equally. Every model is scored on the same 9,269 test reviews. Lianyu will show the app.

## Lianyu (1:05 to 2:20, slide 4, then the app)

Before the talk: open the app in a browser tab. It can take 30 seconds to wake up.

This is our Streamlit app. On the Predict tab I can run two models on the same review. I'll pick Logistic Regression with TF-IDF and DistilBERT.

[Load the Neutral example] On an easy neutral review, both models say neutral, at about 89%.

[Clear the summary and type: I wanted to love this tea. The smell is amazing. The taste is not.]

Now they disagree. Logistic Regression counts words. It sees "love" and "amazing" and says positive, at about 70%. DistilBERT reads the sentence in order, catches "the taste is not", and says neutral, at 87%.

[Click Model Comparison] This tab has the test scores for every model. Ethan will go through them.

If the app is slow: stay on slide 4. It shows the same review and the same two answers.

## Ethan (2:20 to 3:05, slide 5)

We trained 11 models. This table has the main ones, all scored on the same test set.

The first row always guesses positive. It gets 78% accuracy but only 0.29 macro-F1, because it never gets a negative or neutral review right.

Naive Bayes and Logistic Regression land between 0.67 and 0.70. Our neural networks on the same features, the CNN and the embedding model all land in that range too.

DistilBERT is the best in every column: 0.908 accuracy and 0.753 macro-F1. It also took the longest to train, about 11 minutes on a GPU. Logistic Regression took about 20 seconds on a CPU. Sophiya will show where DistilBERT still struggles.

## Sophiya (3:05 to 3:40, slide 6)

Both models do well on positive and negative reviews. Neutral is different. Logistic Regression gets 0.42 F1 on neutral, and DistilBERT gets 0.48.

There are 679 neutral reviews in the test set. DistilBERT got 315 of them right. It called 200 positive and 164 negative.

Three-star reviews are mixed. 72% of them contain the word "but". The reviewer likes one thing and complains about another, and the model has to pick. Shilin will cover what we tried that didn't help.

## Shilin (3:40 to 4:15, slide 7)

Before DistilBERT, we tried three ways to make Naive Bayes better at neutral. Plain Naive Bayes on word counts scores 0.673.

First, a margin rule. If the positive and negative scores were close, we answered neutral. That flipped 122 four- and five-star reviews to neutral, and the score went to 0.671.

Second, ComplementNB, a version of Naive Bayes made for uneven classes. It scored 0.662, and accuracy dropped from 0.860 to 0.816.

Third, TF-IDF weights in place of plain counts. That scored 0.667.

All three came out below plain Naive Bayes. Aniket will finish with our limits and next steps.

## Aniket (4:15 to 5:00, slides 8 and 9)

Our project has four limits.

Neutral is weak. Even DistilBERT gets fewer than half of the neutral reviews right. Our labels come from stars, and a three-star review can read as positive or negative, so some of the error is in the labels. All our numbers come from one sample and one split, so we have no error bars. And DistilBERT needs a GPU to train in reasonable time.

Next, we would get more three-star reviews, since our learning curve was still going up. We would train DistilBERT with more weight on neutral. We would rerun everything with several seeds, and we would test on reviews that aren't about food.

Even with these limits, the model is useful now. It can sort unrated feedback into negative, neutral and positive, so the complaints get read first. It can also flag reviews where the stars and the text disagree.

[next slide] Thank you. We're happy to take questions.
