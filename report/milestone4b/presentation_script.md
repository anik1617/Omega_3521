# Group Omega M4b presentation script

About 5 minutes 10 seconds, 9 slides. Lines in [brackets] are actions, not words to say.

## Aniket (0:00 to 0:30, slides 1 and 2)

Hi, we're Group Omega. I'm Aniket, and with me are Ethan, Lianyu, Shilin and Sophiya.

[next slide]

Our problem in one sentence: given the text of an Amazon food review, predict whether the reviewer was negative, neutral or positive.

The labels come from the stars. One and two stars are negative, three is neutral, four and five are positive. The model only gets the words.

Most feedback, like support emails and comments, has no rating attached. A model trained on reviews, where we do have the rating, can sort that text. Sophiya will show you the data.

## Sophiya (0:30 to 1:10, slide 3)

The Amazon Fine Food dataset has about 568,000 reviews. We took a random sample of 50,000. We removed 3,656 repeated reviews and kept 46,344, so the same review can't be in both training and test.

We cleaned the text by lowercasing it, removing HTML tags, and turning "n't" into "not" so negation stays its own word.

We split them 65% train, 15% validation and 20% test. We tuned on validation and report scores on the 9,269 test reviews.

The classes are very uneven. 78% of the reviews are positive, 15% are negative and only 7% are neutral. Always guessing "positive" gets 78% accuracy.

So we rank models by macro-F1, the plain average of the F1 for each class. Neutral counts as much as positive.

## Lianyu (1:10 to 2:10, slide 4, then the app)

Before the talk: open the app in a browser tab. It can take 30 seconds to wake up.

This is our Streamlit app. The Predict tab runs two models on the same review. I'll pick Logistic Regression with TF-IDF and DistilBERT. TF-IDF turns a review into word scores. Words that appear in almost every review count less, and rarer words count more.

[Load the Neutral example] On an easy neutral review, both models say neutral, at about 89%.

[Clear the summary and type: I wanted to love this tea. The smell is amazing. The taste is not.]

Now they disagree. Logistic Regression gives every word and word pair a weight and adds them up. "Love" and "amazing" have large positive weights, so it says positive, at about 70%.

DistilBERT is a transformer. It reads each word in the context of the words around it. It catches "the taste is not" and says neutral, at 87%.

[Click Model Comparison] This tab has every model's test scores. Ethan will go through them.

If the app is slow: stay on slide 4. It shows the same review and the same two answers.

## Ethan (2:10 to 3:05, slide 5)

We trained 11 models. This table has the main ones.

The first row always guesses positive. It gets 78% accuracy but only 29% macro-F1, because its F1 on negative and neutral is zero.

The next rows use counts of single words and word pairs, about 190,000 features. Naive Bayes treats every word as separate evidence and gets 67.3%. Logistic Regression learns all the weights together and gets 70.2%. We tuned its regularization and class weights on the validation set. Our neural networks, the CNN and the embedding model all land between 68% and 70%. A bigger classifier did not beat Logistic Regression.

DistilBERT is the best in every column: 90.8% accuracy and 75.3% macro-F1. It is a smaller version of BERT, with 6 transformer layers and about 66 million parameters. It was already trained on a large amount of English text. We fine-tuned all of its layers for 3 epochs. The cost is time: about 11 minutes on a GPU, against 20 seconds on a CPU for Logistic Regression.

## Sophiya (3:05 to 3:45, slide 6)

Both models do well on positive and negative reviews. DistilBERT gets 96% F1 on positive and 82% on negative. Neutral is different. Logistic Regression gets 42% F1 on neutral, and DistilBERT gets 48%.

Of the 679 neutral reviews in the test set, DistilBERT got 315 right. It called 200 positive and 164 negative. Its neutral precision is 49% and its recall is 46%. So it misses real neutral reviews and also calls other reviews neutral.

Three-star reviews are mixed. 72% of them contain the word "but", against 41% of positive reviews. The reviewer likes one thing and complains about another. We saw this problem back in our first model, Naive Bayes, and tried to fix it there.

## Shilin (3:45 to 4:30, slide 7)

Naive Bayes had the same weak spot. Its neutral F1 was 36.4%, and its macro-F1 was 67.3%. We tried three fixes.

First, a margin rule. If the positive and negative scores were close, we answered neutral. That made the model worse. It flipped 122 four- and five-star reviews to neutral, and the score went to 67.1%.

Second, ComplementNB, a version of Naive Bayes made for uneven classes. It learns each class from the reviews that are not in that class, which gives small classes more data. Neutral F1 went up a little, from 36.4% to 37.5%, but accuracy dropped from 86% to 81.6%. Macro-F1 fell to 66.2%.

Third, TF-IDF weights in place of plain counts. Naive Bayes is built for counts, and it scored 66.7%.

All three came out below plain Naive Bayes. Tuning a word-count model was not enough.

## Aniket (4:30 to 5:10, slides 8 and 9)

Even DistilBERT gets fewer than half of the neutral reviews right. Our labels come from stars, and a three-star review can read as positive or negative, so some of the error is in the labels. Our numbers come from one sample, one split and one seed, so we have no error bars. DistilBERT cuts a review off at 256 tokens, and about 8% of ours are longer. And it needs a GPU.

Next, we would get more three-star reviews, since our learning curve was still going up. We trained DistilBERT with every review weighted the same, so we would give neutral more weight in the loss. We would rerun with several seeds, and test on reviews that aren't about food.

[next slide] Thank you. We're happy to take questions.
