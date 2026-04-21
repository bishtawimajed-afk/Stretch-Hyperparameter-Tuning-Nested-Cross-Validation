# Stretch-Hyperparameter-Tuning-Nested-Cross-Validation
------------------Part 1 Analysis----------------::
After running the systematic grid search on the Random Forest model, the best results came from a max_depth of 5, min_samples_split of 5, and 100 n_estimators. This configuration gave me an F1 score of 0.4821.

What I noticed from these results is that the model actually performed better with a shallower depth (max_depth: 5) rather than deeper trees. This tells me that for this telecom dataset, if I let the trees grow too deep, they start to overfit—meaning they just memorize the training data instead of actually learning the patterns.

The F1 score itself is quite low (around 48%), which shows that the model is having a hard time balancing precision and recall for predicting customer churn. Looking at the heatmap I generated, I can see that the performance starts to plateau (it stops improving) once we reach 100 trees. So, simply adding more trees or making the model more complex won't really help much. If I were to take this further, I’d probably focus more on feature engineering or trying different regularization techniques rather than just expanding the grid search.

------------------Part 2 Analysis-------------------::
In this part, I used Nested Cross-Validation to get a fair comparison between the Random Forest and the Decision Tree. I chose this method because it’s much more reliable than a simple grid search, as it helps avoid any bias during the tuning process.

What I found:

Random Forest performed better overall, with an "Honest" score of 0.4912, while the Decision Tree was a bit lower at 0.4677.

The most interesting result was the Gap. For the Random Forest, the gap was actually negative (-0.0091). This is a great sign! It means the model didn't just look good during tuning but was actually very stable when tested on totally new data.

The Decision Tree had a tiny positive gap (0.0019), which shows it also generalized okay, but it just wasn't as strong as the Random Forest in terms of the final F1 score.

Conclusion:
After looking at these numbers, I can confidently say that Random Forest is the better model for this churn dataset. The Nested CV confirms that the results I got in Part 1 weren't just "lucky" numbers from tuning; they represent a real ability to predict whether a customer will leave or not.