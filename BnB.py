import cv2
import numpy as np
import urllib.request
import os

def download_test_image(url, filename):
    if not os.path.exists(filename):
        print(f"Downloading image: {filename}")
        try:
            urllib.request.urlretrieve(url, filename)
        except Exception as e:
            print(f"Error downloading image: {e}")
            exit()

# Branch and Bound Feature Matching
def branch_and_bound_feature_matching(image1_path, image2_path):
    image1 = cv2.imread(image1_path, cv2.IMREAD_GRAYSCALE)
    image2 = cv2.imread(image2_path, cv2.IMREAD_GRAYSCALE)

    if image1 is None or image2 is None:
        raise FileNotFoundError("One or both image paths are invalid or missing.")

    orb = cv2.ORB_create()
    kp1, des1 = orb.detectAndCompute(image1, None)
    kp2, des2 = orb.detectAndCompute(image2, None)

    if des1 is None or des2 is None:
        print("Could not compute descriptors.")
        return None

    matches = []

    for i, descriptor1 in enumerate(des1):
        min_distance = float('inf')
        best_match = None

        for j, descriptor2 in enumerate(des2):
            distance = np.sum(np.bitwise_xor(descriptor1, descriptor2))
            if distance < min_distance:
                min_distance = distance
                best_match = cv2.DMatch(i, j, 0, float(min_distance))

        if best_match:
            matches.append(best_match)

    matches = sorted(matches, key=lambda x: x.distance)

    matched_img = cv2.drawMatches(image1, kp1, image2, kp2, matches[:10], None, flags=2)
    return matched_img

def main():
    # Working image from Wikimedia (classic Lena photo)
    #img_url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg"
    baboon_url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/baboon.jpg"
    image1 = "baboon1.png"
    image2 = "baboon2.png"

    download_test_image(baboon_url, image1)
    download_test_image(baboon_url, image2)

    result = branch_and_bound_feature_matching(image1, image2)

    if result is not None:
        cv2.imshow("Feature Matching (Branch & Bound)", result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
