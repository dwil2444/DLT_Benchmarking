import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_results():

    # #Plot dlt 
    # x_axis = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]
    # y_axis = [0.636391117842731, 4.588004021068536, 0.6742454214376848, 4.5082703177032535, 0.8401791158166664, 6.840179115816672, 0.9028742792964543, 8.105808264626534, 0.8870130967636727, 8.23026252468129, 0.9913017748280866, 9.779180562706875]
    # with_or_without_discourse = ["No Discourse", "With Discourse", "No Discourse", "With Discourse","No Discourse", "With Discourse","No Discourse", "With Discourse","No Discourse", "With Discourse","No Discourse", "With Discourse"]
    
    # df_1 = pd.DataFrame({
    #     "CEFR Complexity Level" : x_axis,
    #     "DLT Score" : y_axis,
    #     "With or Without Discourse" : with_or_without_discourse
    # })

    # #Plot dlt only without discourse
    # df_no_discourse = pd.DataFrame({
    #     "CEFR Complexity Level" : [1, 2, 3, 4, 5, 6],
    #     "DLT Score (No Discourse)" : [y for y in y_axis if y_axis.index(y) % 2 == 0],
    # })


    # #Plot dlt only with discourse
    # df_with_discourse = pd.DataFrame({
    #     "CEFR Complexity Level" : [1, 2, 3, 4, 5, 6],
    #     "DLT Score (With Discourse)" : [y for y in y_axis if y_axis.index(y) % 2 != 0],
    # })


    # #Plot Both
    # # accuracy_pointplot = plt.figure(figsize = (10, 7))
    # # accuracy_pointplot = sns.pointplot(data=df_1, x="CEFR Complexity Level", y="DLT Score", hue="With or Without Discourse")

    # #Plot with NO discourse
    # # accuracy_pointplot = plt.figure(figsize = (10, 7))
    # # accuracy_pointplot = sns.pointplot(data=df_no_discourse, x="CEFR Complexity Level", y="DLT Score (No Discourse)")

    # #Plot WITH discourse
    # accuracy_pointplot = plt.figure(figsize = (10, 7))
    # accuracy_pointplot = sns.pointplot(data=df_with_discourse, x="CEFR Complexity Level", y="DLT Score (With Discourse)", color="orange")
    
    
    # accuracy_pointplot.set_xticklabels(accuracy_pointplot.get_xticklabels(), rotation=45) # https://www.statology.org/seaborn-rotate-axis-labels/
    # figure = accuracy_pointplot.get_figure()
    # figure.savefig("figures/dlt_with_discourse_CEFR_avgs.jpg")
    # figure.savefig("figures/dlt_with_discourse_CEFR_avgs.svg")


    #Plot length
    x_axis = [1, 2, 3, 4, 5, 6]
    y_axis = [7.290322580645161, 8.977869986168741, 13.70893191755153, 16.467807660961697, 17.006864988558352, 19.03030303030303]

    df_length = pd.DataFrame({
        "CEFR Score" : x_axis,
        "Average Sentence Length" : y_axis,
    })

    accuracy_pointplot = plt.figure(figsize = (10, 7))
    accuracy_pointplot = sns.pointplot(data=df_length, x="CEFR Score", y="Average Sentence Length", color="blue")
    accuracy_pointplot.set_xticklabels(accuracy_pointplot.get_xticklabels(), rotation=45) # https://www.statology.org/seaborn-rotate-axis-labels/
    figure = accuracy_pointplot.get_figure()
    figure.savefig("figures/length_CEFR_avgs.jpg")
    figure.savefig("figures/length_CEFR_avgs.svg")




if __name__ == "__main__":
    plot_results()