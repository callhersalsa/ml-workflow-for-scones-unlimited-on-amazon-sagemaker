import json
import sagemaker
import boto3
import base64
from sagemaker.serializers import IdentitySerializer

# serializeImageData function
s3 = boto3.client('s3')

def lambda_handler(event, context):
    """A function to serialize target data from S3"""

    # Get the s3 address from the Step Function event input
    key = event["s3_key"] ## TODO: fill in
    bucket = event["s3_bucket"] ## TODO: fill in

    # Download the data from s3 to /tmp/image.png
    ## TODO: fill in
    s3.download_file(bucket, key, "/tmp/image.png")

    # We read the data from a file
    with open("/tmp/image.png", "rb") as f:
        image_data = base64.b64encode(f.read())

    # Pass the data back to the Step Function
    print("Event:", event.keys())
    return {
        'statusCode': 200,
        'body': {
            "image_data": image_data,
            "s3_bucket": bucket,
            "s3_key": key,
            "inferences": []
        }
    }

# imageClassifier function
ENDPOINT = "image-classification-2025-10-06-09-19-20-156"

def lambda_handler(event, context):
    image = base64.b64decode(event["image_data"])

    predictor = sagemaker.predictor.Predictor(
        endpoint_name=ENDPOINT
    )
    predictor.serializer = IdentitySerializer("image/png")

    inferences = predictor.predict(image)

    event["inferences"] = inferences.decode('utf-8')
    return {
        'statusCode': 200,
        'body': json.dumps(event)
    }

# filterLowConfidence function
THRESHOLD = 0.93

def lambda_handler(event, context):
    inferences = json.loads(event["inferences"])

    meets_threshold = max(inferences) > THRESHOLD

    if meets_threshold:
        pass
    else:
        raise Exception("THRESHOLD_CONFIDENCE_NOT_MET")

    return {
        'statusCode': 200,
        'body': json.dumps(event)
    }
