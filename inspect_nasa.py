import scipy.io
import numpy as np

mat = scipy.io.loadmat(
    r"Battery-Data-Set-main\B0005.mat"
)

battery = mat["B0005"][0][0][0][0]

for cycle in battery:

    if cycle[0][0] == "discharge":

        data = cycle[3][0][0]

        print("Length =", len(data))

        for i in range(len(data)):

            try:
                arr = data[i]

                print("\nINDEX:", i)
                print("TYPE :", type(arr))
                print("SHAPE:", np.shape(arr))

                if hasattr(arr, "__len__"):
                    try:
                        print(
                            "FIRST VALUES:",
                            np.array(arr).flatten()[:10]
                        )
                    except:
                        pass

            except Exception as e:
                print(i, e)

        break