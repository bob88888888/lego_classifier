# lego_classifier
A lego brick classifier that classifies 14 types of lego bricks. I had tried and experimented it with my own CNN model, ResNet18, ResNet50, EfficientNetB0 and EfficientNetB2. Out of them all. EfficientNetB2 performs the best and reached up to about 75% accuracy. After that, I had done some fine-tuning with the model and got a further 85% accuracy in average. The main goal of the project is to see and findout how good/best light-weight model for predicting lego bricks so it can be used on an edge device like a Raspberry Pi. The code for this model is in the legoClassifier_mini file.
<img width="1262" height="576" alt="image" src="https://github.com/user-attachments/assets/51393d1a-c98d-45ba-aba0-7cc4c326cf22" />
I had uploaded the project on to hugging face space to see if the model works: https://huggingface.co/spaces/Bob88888888/LEGO-Brick-Classifier 

I had also created a classifier with a larger model called legoClassifier_Big. The goal is to determine how larger models behave to the lego dataset and how well will the result of the prediction will be. I had experimented on my own CNN model, DenseNet169,  VGG19, and EfficientNetB7. EffcientNetB7 was the most accurate model out of them all so the final model used for the project was EfficientNetB7. 
<img width="1258" height="562" alt="image" src="https://github.com/user-attachments/assets/3946924f-e99c-48cb-8a46-825df48b15ff" />
I had also uploaded the model to hugging face spaces: https://huggingface.co/spaces/Bob88888888/lego_classifier_big
