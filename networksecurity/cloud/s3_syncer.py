import os

class S3Syncer:
    def sync_folder_to_s3(self, folder: str, aws_bucket_url: str):
        """
        Syncs a local folder to an S3 bucket using the AWS CLI.

        Args:
            folder (str): The local folder path to sync.
            aws_bucket_url (str): The S3 bucket URL (e.g., s3://my-bucket-name).
        """
        command = f"aws s3 sync {folder} {aws_bucket_url}"
        os.system(command)
        
        
    def sync_folder_from_s3(self, aws_bucket_url: str, folder: str):
        """
        Syncs an S3 bucket to a local folder using the AWS CLI.

        Args:
            aws_bucket_url (str): The S3 bucket URL (e.g., s3://my-bucket-name).
            folder (str): The local folder path to sync to.
        """
        command = f"aws s3 sync {aws_bucket_url} {folder}"
        os.system(command)