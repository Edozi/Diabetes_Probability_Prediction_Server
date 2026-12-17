
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>

/* =========================================
   GLOBAL CONFIGURATION PARAMETERS
   ========================================= */

int PORT_NUMBER = 60000;
int MAX_SAMPLES = 10000;
int MAX_FEATURES = 100;
int STRING_BUFFER_LIMIT = 100;
int PREPROC_THREAD_LIMIT = 128;
int CV_FOLDS = 10;

int DEFAULT_K = 5;
int DATASET_FEATURE_COUNT = 8;


/* =========================================
   DATASET STRUCTURE
   ========================================= */

typedef struct {

    double *features;
    int *outcomes;

    double *featureMin;
    double *featureMax;

    int sampleCount;
    int featureCount;

} Dataset;

typedef struct {
    Dataset *dataset;
    int featureIndex;
} NormalizationThreadArgs;

/* Fold Structs */
typedef struct {
    double distance;
    int outcome;
} Neighbor;


typedef struct {
    Dataset *dataset;

    int foldIndex;
    int startIndex;
    int endIndex;
    int k;

    double accuracy;
    int correctPredictions;
} FoldThreadArgs;

/* =========================================
   EXPECTED CSV HEADER
   ========================================= */

static const char *expectedHeader[] = {

    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome"

};


/* =========================================
   FUNCTION DECLARATIONS
   ========================================= */

static char *trimWhitespace(char *str);

static int parseDouble(const char *text, double *value);

static int validateHeader(char *line);

static int parsePatientRecord(
    char *line,
    double *features,
    int *outcome
);

int loadDataset(const char *filename, Dataset *dataset);

void freeDataset(Dataset *dataset);


/* =========================================
   REMOVE LEADING/TRAILING WHITESPACE
   ========================================= */

static char *trimWhitespace(char *str)
{
    while (isspace((unsigned char)*str)) {
        str++;
    }

    if (*str == '\0') {
        return str;
    }

    char *end = str + strlen(str) - 1;

    while (end > str && isspace((unsigned char)*end)) {
        end--;
    }

    *(end + 1) = '\0';

    return str;
}


/* =========================================
   PARSE NUMERIC VALUE
   ========================================= */

static int parseDouble(const char *text, double *value)
{
    char *endptr;

    errno = 0;

    double result = strtod(text, &endptr);

    if (text == endptr || errno == ERANGE) {
        return 0;
    }

    while (isspace((unsigned char)*endptr)) {
        endptr++;
    }

    if (*endptr != '\0' || !isfinite(result)) {
        return 0;
    }

    *value = result;

    return 1;
}


/* =========================================
   VALIDATE CSV HEADER
   ========================================= */

static int validateHeader(char *line)
{
    char *cursor = line;

    for (int i = 0; i <= DATASET_FEATURE_COUNT; i++) {

        char *field = cursor;
        char *comma = strchr(cursor, ',');

        if (i < DATASET_FEATURE_COUNT) {

            if (comma == NULL) {
                return 0;
            }

            *comma = '\0';
            cursor = comma + 1;

        } else {

            if (comma != NULL) {
                return 0;
            }
        }

        field = trimWhitespace(field);

        if (strcmp(field, expectedHeader[i]) != 0) {
            return 0;
        }
    }

    return 1;
}


/* =========================================
   PARSE ONE PATIENT RECORD
   ========================================= */

static int parsePatientRecord(
    char *line,
    double *features,
    int *outcome
)
{
    char *cursor = line;

    for (int i = 0; i <= DATASET_FEATURE_COUNT; i++) {

        char *field = cursor;
        char *comma = strchr(cursor, ',');

        if (i < DATASET_FEATURE_COUNT) {

            if (comma == NULL) {
                return 0;
            }

            *comma = '\0';
            cursor = comma + 1;

        } else {

            if (comma != NULL) {
                return 0;
            }
        }

        field = trimWhitespace(field);

        /* Reject empty or excessively long fields */
        if (*field == '\0' ||
            strlen(field) >= (size_t)STRING_BUFFER_LIMIT) {

            return 0;
        }

        double value;

        if (!parseDouble(field, &value)) {
            return 0;
        }

        if (i < DATASET_FEATURE_COUNT) {

            features[i] = value;

        } else {

            if (value != 0.0 && value != 1.0) {
                return 0;
            }

            *outcome = (int)value;
        }
    }

    return 1;
}


/* =========================================
   FREE DATASET MEMORY
   ========================================= */

void freeDataset(Dataset *dataset)
{
    if (dataset == NULL) {
        return;
    }

    free(dataset->features);
    free(dataset->outcomes);
    free(dataset->featureMin);
    free(dataset->featureMax);

    dataset->features = NULL;
    dataset->outcomes = NULL;
    dataset->featureMin = NULL;
    dataset->featureMax = NULL;

    dataset->sampleCount = 0;
    dataset->featureCount = 0;
}


/* =========================================
   LOAD DATASET FROM CSV
   ========================================= */

int loadDataset(const char *filename, Dataset *dataset)
{
    FILE *file;

    if (filename == NULL || dataset == NULL) {

        fprintf(stderr, "[ERROR] Invalid dataset arguments.\n");

        return 0;
    }

    /* Initialize dataset */
    dataset->features = NULL;
    dataset->outcomes = NULL;
    dataset->sampleCount = 0;
    dataset->featureCount = 0;

    /* Validate configuration */
    if (MAX_SAMPLES <= 0 ||
        MAX_FEATURES < DATASET_FEATURE_COUNT ||
        DATASET_FEATURE_COUNT <= 0 ||
        STRING_BUFFER_LIMIT <= 1) {

        fprintf(stderr, "[ERROR] Invalid global configuration.\n");

        return 0;
    }

    /* Each field is limited by STRING_BUFFER_LIMIT. */
    char line[STRING_BUFFER_LIMIT * (DATASET_FEATURE_COUNT + 1)];

    /* VERIFY FILE EXISTENCE */
    file = fopen(filename, "r");

    if (file == NULL) {
        perror("[ERROR] Unable to open dataset file");
        return 0;
    }
    printf("[INFO] Dataset opened successfully: %s\n", filename);


    /* VALIDATE CSV HEADER */
    if (fgets(line, sizeof(line), file) == NULL) {
        fprintf(stderr, "[ERROR] CSV file is empty.\n");
        fclose(file);
        return 0;
    }

    if (strchr(line, '\n') == NULL && !feof(file)) {
        fprintf(stderr, "[ERROR] CSV header exceeds buffer limit.\n");
        fclose(file);
        return 0;
    }

    line[strcspn(line, "\r\n")] = '\0';

    if (!validateHeader(line)) {
        fprintf(stderr, "[ERROR] Invalid CSV header.\n");
        fclose(file);
        return 0;
    }

    printf("[INFO] CSV header validated successfully.\n");


    /* DYNAMIC MEMORY ALLOCATION */

    dataset->features = malloc(
        (size_t)MAX_SAMPLES *
        (size_t)MAX_FEATURES *
        sizeof(*dataset->features)
    );

    dataset->outcomes = malloc(
        (size_t)MAX_SAMPLES *
        sizeof(*dataset->outcomes)
    );

    if (dataset->features == NULL ||
        dataset->outcomes == NULL) {
        fprintf(stderr, "[ERROR] Memory allocation failed.\n");
        freeDataset(dataset);
        fclose(file);
        return 0;
    }
    printf("[INFO] Memory allocation successful.\n");


    /* READ PATIENT RECORDS */

    int lineNumber = 1;
    while (fgets(line, sizeof(line), file) != NULL) {
        lineNumber++;

        if (strchr(line, '\n') == NULL && !feof(file)) {

            fprintf(stderr, "[ERROR] CSV line %d exceeds buffer limit.\n", lineNumber);

            freeDataset(dataset);
            fclose(file);
            return 0;
        }

        line[strcspn(line, "\r\n")] = '\0';
        if (trimWhitespace(line)[0] == '\0') {
            continue;
        }


        /* CHECK MAXIMUM CAPACITY */
        if (dataset->sampleCount >= MAX_SAMPLES) {

            fprintf(stderr,"[ERROR] Maximum sample limit (%d) exceeded.\n", MAX_SAMPLES);

            freeDataset(dataset);
            fclose(file);
            return 0;
        }


        /* PARSE PATIENT RECORD */
        int index = dataset->sampleCount;

        /* Each patient occupies MAX_FEATURES consecutive positions in the matrix. */
        double *currentFeatures = dataset->features + (size_t)index * MAX_FEATURES;

        if (!parsePatientRecord(line, currentFeatures, &dataset->outcomes[index])) {

            fprintf(stderr, "[ERROR] Malformed record at CSV line %d.\n", lineNumber);

            freeDataset(dataset); 
            fclose(file); 
            return 0;
        }

        dataset->sampleCount++;
    }


    /* CHECK FILE READING ERRORS */

    if (ferror(file)) {

        perror("[ERROR] Error reading CSV file");

        freeDataset(dataset); 
        fclose(file); 
        return 0;
    }

    fclose(file);


    /* FINAL DATASET VALIDATION */

    if (dataset->sampleCount == 0) {

        fprintf(stderr, "[ERROR] No patient records found.\n"); 
        freeDataset(dataset); 
        return 0;
    }

    dataset->featureCount = DATASET_FEATURE_COUNT;


    /* DISPLAY DATASET INFORMATION */

    printf("\n");
    printf("========================================\n");
    printf("       DATASET LOADING COMPLETED\n");
    printf("========================================\n");

    printf("Total patient records : %d\n", dataset->sampleCount);
    printf("Total data columns : %d\n", dataset->featureCount + 1);

    printf("Actual input features : %d\n", dataset->featureCount);

    printf("========================================\n");

    return 1;
}

/* =========================================
   NORMALIZING FUNCTION
   ========================================= */
void *normalizeFeature(void *arg)
{
    NormalizationThreadArgs *threadArgs =
        (NormalizationThreadArgs *)arg;

    Dataset *dataset = threadArgs->dataset;
    int featureIndex = threadArgs->featureIndex;

    double minValue = dataset->features[featureIndex];
    double maxValue = dataset->features[featureIndex];

    /*
     * First pass: calculate the minimum and maximum
     * values for this feature.
     */
    for (int i = 1; i < dataset->sampleCount; i++) {

        size_t index = (size_t)i * MAX_FEATURES + featureIndex;
        double value = dataset->features[index];

        if (value < minValue) {
            minValue = value;
        }

        if (value > maxValue) {
            maxValue = value;
        }
    }

    /* Preserve the original minimum and maximum values. */
    dataset->featureMin[featureIndex] = minValue;
    dataset->featureMax[featureIndex] = maxValue;

    /*
     * Second pass: normalize every value in this feature.
     */
    if (maxValue == minValue) {

        /* Avoid division by zero for constant features. */
        for (int i = 0; i < dataset->sampleCount; i++) {

            size_t index = (size_t)i * MAX_FEATURES + featureIndex;
            dataset->features[index] = 0.0;
        }

    } else {

        for (int i = 0; i < dataset->sampleCount; i++) {

            size_t index = (size_t)i * MAX_FEATURES + featureIndex;
            double value = dataset->features[index];

            dataset->features[index] =
                (value - minValue) / (maxValue - minValue);
        }
    }

    printf("[Thread %d] %-24s : min=%.2f, max=%.2f -> Normalized.\n",
       featureIndex,
       expectedHeader[featureIndex],
       minValue,
       maxValue);

    return NULL;
}

int normalizeDataset(Dataset *dataset)
{
    if (dataset == NULL ||
        dataset->features == NULL ||
        dataset->sampleCount <= 0 ||
        dataset->featureCount != DATASET_FEATURE_COUNT) {

        fprintf(stderr, "Invalid dataset for normalization.\n");
        return -1;
    }

    if (DATASET_FEATURE_COUNT > PREPROC_THREAD_LIMIT) {
        fprintf(stderr, "Feature count exceeds preprocessing thread limit.\n");
        return -1;
    }

    /* Allocate storage for original feature boundaries. */
    dataset->featureMin = calloc(MAX_FEATURES, sizeof(double));
    dataset->featureMax = calloc(MAX_FEATURES, sizeof(double));

    if (dataset->featureMin == NULL || dataset->featureMax == NULL) {

        fprintf(stderr, "Failed to allocate normalization boundaries.\n");

        free(dataset->featureMin);
        free(dataset->featureMax);

        dataset->featureMin = NULL;
        dataset->featureMax = NULL;

        return -1;
    }

    pthread_t threads[DATASET_FEATURE_COUNT];

    NormalizationThreadArgs threadArgs[DATASET_FEATURE_COUNT];

    pthread_attr_t threadAttributes;

    int createdThreads = 0;
    int status = 0;

    /* Initialize pthread attributes. */
    int rc = pthread_attr_init(&threadAttributes);

    if (rc != 0) {
        fprintf(stderr, "pthread_attr_init failed: %s\n", strerror(rc));
        return -1;
    }

    /* Explicitly configure threads as joinable. */
    rc = pthread_attr_setdetachstate(
        &threadAttributes,
        PTHREAD_CREATE_JOINABLE
    );

    if (rc != 0) {
        fprintf(stderr, "pthread_attr_setdetachstate failed: %s\n",
                strerror(rc));

        pthread_attr_destroy(&threadAttributes);
        return -1;
    }

    printf("\n [SERVER] Spawning %d normalization threads...\n",
           DATASET_FEATURE_COUNT);

    /* Create one thread for each feature. */
    for (int i = 0; i < DATASET_FEATURE_COUNT; i++) {

        threadArgs[i].dataset = dataset;
        threadArgs[i].featureIndex = i;

        rc = pthread_create(
            &threads[i],
            &threadAttributes,
            normalizeFeature,
            &threadArgs[i]
        );

        if (rc != 0) {
            fprintf(stderr, "Failed to create thread %d: %s\n",
                    i, strerror(rc));

            status = -1;
            break;
        }

        createdThreads++;
    }

    /* Release the attribute object. */
    rc = pthread_attr_destroy(&threadAttributes);

    if (rc != 0) {
        fprintf(stderr, "pthread_attr_destroy failed: %s\n", strerror(rc));
        status = -1;
    }

    /*
     * Wait for every successfully created thread.
     * The main thread must not use the normalized dataset
     * until these joins have completed.
     */
    for (int i = 0; i < createdThreads; i++) {

        rc = pthread_join(threads[i], NULL);

        if (rc != 0) {
            fprintf(stderr, "pthread_join failed for thread %d: %s\n",
                    i + 1, strerror(rc));

            status = -1;
        }
    }

    if (status != 0) {
        return -1;
    }

    printf("\n [SERVER] All normalization threads joined successfully.\n");

    return 0;
}

int exportNormalizedDataset(const Dataset *dataset, const char *filename)
{
    if (dataset == NULL ||
        dataset->features == NULL ||
        dataset->outcomes == NULL ||
        dataset->sampleCount <= 0) {

        fprintf(stderr, "[SERVER] Invalid dataset for export.\n");
        return -1;
    }

    FILE *file = fopen(filename, "w");

    if (file == NULL) {
        perror("[SERVER] Could not create normalized CSV");
        return -1;
    }

    /* Write the CSV header. */
    for (int j = 0; j < dataset->featureCount; j++) {
        fprintf(file, "%s,", expectedHeader[j]);
    }

    fprintf(file, "Outcome\n");

    /* Write normalized patient records. */
    for (int i = 0; i < dataset->sampleCount; i++) {

        for (int j = 0; j < dataset->featureCount; j++) {

            size_t index = (size_t)i * MAX_FEATURES + j;

            if (fprintf(file, "%.10f,", dataset->features[index]) < 0) {
                fprintf(stderr, "[SERVER] Error writing feature data.\n");
                fclose(file);
                return -1;
            }
        }

        if (fprintf(file, "%d\n", dataset->outcomes[i]) < 0) {
            fprintf(stderr, "[SERVER] Error writing outcome data.\n");
            fclose(file);
            return -1;
        }
    }

    if (fclose(file) != 0) {
        perror("[SERVER] Error closing normalized CSV");
        return -1;
    }

    printf("[SERVER] Normalized dataset is saved as \"%s\".\n", filename);

    return 0;
}

/* =========================================
   CROSS VALIDATION FUNCTIONS
   ========================================= */
double calculateEuclideanDistance(
    const Dataset *dataset,
    int patientA,
    int patientB
)
{
    double sum = 0.0;

    for (int j = 0; j < dataset->featureCount; j++) {

        size_t indexA = (size_t)patientA * MAX_FEATURES + j;
        size_t indexB = (size_t)patientB * MAX_FEATURES + j;

        double difference =
            dataset->features[indexA] - dataset->features[indexB];

        sum += difference * difference;
    }

    return sqrt(sum);
}

int compareNeighbors(const void *a, const void *b)
{
    const Neighbor *neighborA = (const Neighbor *)a;
    const Neighbor *neighborB = (const Neighbor *)b;

    if (neighborA->distance < neighborB->distance) {
        return -1;
    }

    if (neighborA->distance > neighborB->distance) {
        return 1;
    }

    return 0;
}

/* This is the main cross validation k-NN function */
void *crossValidationWorker(void *arg)
{
    FoldThreadArgs *args = (FoldThreadArgs *)arg;

    Dataset *dataset = args->dataset;

    int trainingCount = dataset->sampleCount -
                        (args->endIndex - args->startIndex + 1);

    /* Allocate neighbor storage for this worker. */
    Neighbor *neighbors = malloc(
        (size_t)trainingCount * sizeof(Neighbor)
    );

    if (neighbors == NULL) {
        fprintf(stderr, "[Fold Thread %d] Memory allocation failed.\n",
                args->foldIndex);

        args->accuracy = 0.0;
        args->correctPredictions = -1;

        return NULL;
    }

    int correct = 0;

    /* Process every patient in the assigned test fold. */
    for (int testIndex = args->startIndex;
         testIndex <= args->endIndex;
         testIndex++) {

        int neighborCount = 0;

        /*
         * Calculate distances to every training patient.
         * Patients inside this worker's test fold are excluded.
         */
        for (int trainIndex = 0;
             trainIndex < dataset->sampleCount;
             trainIndex++) {

            if (trainIndex >= args->startIndex &&
                trainIndex <= args->endIndex) {

                continue;
            }

            neighbors[neighborCount].distance =
                calculateEuclideanDistance(
                    dataset,
                    testIndex,
                    trainIndex
                );

            neighbors[neighborCount].outcome =
                dataset->outcomes[trainIndex];

            neighborCount++;
        }

        /* Sort training patients by distance. */
        qsort(
            neighbors,
            (size_t)neighborCount,
            sizeof(Neighbor),
            compareNeighbors
        );

        /* Majority voting among the k nearest neighbors. */
        int diabeticCount = 0;

        for (int n = 0; n < args->k; n++) {

            if (neighbors[n].outcome == 1) {
                diabeticCount++;
            }
        }

        /*
         * Predict diabetes if at least 50% of
         * the nearest neighbors have Outcome = 1.
         */
        int predictedOutcome =
            (diabeticCount * 2 >= args->k) ? 1 : 0;

        /* Compare prediction with actual outcome. */
        if (predictedOutcome == dataset->outcomes[testIndex]) {
            correct++;
        }
    }

    int testCount = args->endIndex - args->startIndex + 1;

    args->correctPredictions = correct;
    args->accuracy = ((double)correct / testCount) * 100.0;

    printf(
        "[Fold Thread %d] Testing samples [%d..%d] -> Accuracy: %.2f%%\n",
        args->foldIndex,
        args->startIndex,
        args->endIndex,
        args->accuracy
    );

    free(neighbors);

    return NULL;
}

/* This is the cross validation workflow orchestrator */
int runCrossValidation(Dataset *dataset, int k)
{
    if (dataset == NULL ||
        dataset->features == NULL ||
        dataset->outcomes == NULL ||
        dataset->sampleCount <= 0) {

        fprintf(stderr, "[SERVER] Invalid dataset for cross-validation.\n");
        return -1;
    }

    if (CV_FOLDS <= 1 || CV_FOLDS > dataset->sampleCount) {
        fprintf(stderr, "[SERVER] Invalid number of cross-validation folds.\n");
        return -1;
    }

    int largestFoldSize =
        (dataset->sampleCount / CV_FOLDS) +
        ((dataset->sampleCount % CV_FOLDS) > 0);

    int smallestTrainingCount =
        dataset->sampleCount - largestFoldSize;

    if (k <= 0 || k > smallestTrainingCount) {

        fprintf(stderr, "[SERVER] Invalid k value.\n");
        return -1;
    }

    pthread_t threads[CV_FOLDS];

    FoldThreadArgs threadArgs[CV_FOLDS];

    int baseFoldSize = dataset->sampleCount / CV_FOLDS;
    int remainder = dataset->sampleCount % CV_FOLDS;

    int currentStart = 0;
    int createdThreads = 0;
    int status = 0;

    printf(
        "\n[SERVER] Starting %d-Fold Cross Validation (k=%d) with %d threads...\n",
        CV_FOLDS,
        k,
        CV_FOLDS
    );

    /* Create one worker for each fold. */
    for (int i = 0; i < CV_FOLDS; i++) {

        int foldSize = baseFoldSize;

        /*
         * Distribute the remaining records among
         * the first 'remainder' folds.
         */
        if (i < remainder) {
            foldSize++;
        }

        threadArgs[i].dataset = dataset;
        threadArgs[i].foldIndex = i;
        threadArgs[i].startIndex = currentStart;
        threadArgs[i].endIndex = currentStart + foldSize - 1;
        threadArgs[i].k = k;

        threadArgs[i].accuracy = 0.0;
        threadArgs[i].correctPredictions = 0;

        currentStart += foldSize;

        int rc = pthread_create(
            &threads[i],
            NULL,
            crossValidationWorker,
            &threadArgs[i]
        );

        if (rc != 0) {
            fprintf(stderr,
                    "[SERVER] Failed to create fold thread %d: %s\n",
                    i, strerror(rc));

            status = -1;
            break;
        }

        createdThreads++;
    }

    /* Wait for all successfully created workers. */
    for (int i = 0; i < createdThreads; i++) {

        int rc = pthread_join(threads[i], NULL);

        if (rc != 0) {
            fprintf(stderr,
                    "[SERVER] Failed to join fold thread %d: %s\n",
                    i, strerror(rc));

            status = -1;
        }
    }

    if (status != 0 || createdThreads != CV_FOLDS) {
        fprintf(stderr,
                "[SERVER] Cross-validation could not complete all folds.\n");
        return -1;
    }

    /*
     * Calculate the arithmetic mean of the ten
     * individual fold accuracies.
     */
    double totalAccuracy = 0.0;

    for (int i = 0; i < CV_FOLDS; i++) {

        if (threadArgs[i].correctPredictions < 0) {
            fprintf(stderr,
                    "[SERVER] Fold %d failed during execution.\n", i);
            return -1;
        }

        totalAccuracy += threadArgs[i].accuracy;
    }

    double overallAccuracy = totalAccuracy / CV_FOLDS;

    printf(
        "[SERVER] %d-Fold Cross Validation Completed. Overall Accuracy: %.2f%%\n",
        CV_FOLDS,
        overallAccuracy
    );

    return 0;
}


/* =========================================
   MAIN FUNCTION
   ========================================= */

int main(void)
{
    Dataset dataset = {0};

    printf("\n");
    printf("========================================\n");
    printf("    MULTITHREADED DIABETES k-NN SERVER\n");
    printf("========================================\n\n");


    /* STAGE 1: DATASET LOADING */

    printf("[SERVER] Initializing dataset loading...\n\n");

    if (!loadDataset("diabetes.csv", &dataset)) {

        fprintf(stderr,
                "\n[SERVER] Dataset initialization failed.\n");

        return 1;
    }

    printf("\n[SERVER] Dataset successfully loaded into memory.\n");
    /* CSV PARSING COMPLETED */


    /* Stage 2: Normalize features using eight threads. */
    if (normalizeDataset(&dataset) != 0) {
        fprintf(stderr, "Dataset normalization failed.\n");
        freeDataset(&dataset);
        return 1;
    }

    /* Exporting the Normalized dataset */
    if (exportNormalizedDataset(&dataset , "Normalized_diabetes.csv") != 0) {
        fprintf(stderr, "Normalized Dataset export failed.\n");
        freeDataset(&dataset);
        return 1;
    }

    /* STAGE 3: Perform 10-fold cross-validation. */
    if (runCrossValidation(&dataset, DEFAULT_K) != 0) {
        fprintf(stderr, "[SERVER] Cross-validation failed.\n");
        freeDataset(&dataset);
        return EXIT_FAILURE;
    }




    /* RELEASE MEMORY */

    freeDataset(&dataset);

    printf("[MAIN] Dataset memory released.\n");

    return 0;
}
