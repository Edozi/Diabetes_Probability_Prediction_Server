
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <errno.h>
#include <math.h>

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

    int sampleCount;
    int featureCount;

} Dataset;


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

    dataset->features = NULL;
    dataset->outcomes = NULL;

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

    printf("[SERVER]] Initializing dataset loading...\n\n");

    if (!loadDataset("diabetes.csv", &dataset)) {

        fprintf(stderr,
                "\n[SERVER] Dataset initialization failed.\n");

        return 1;
    }

    printf("\n[SERVER] Dataset successfully loaded into memory.\n");
    /* CSV PARSING COMPLETED */

    


    /* RELEASE MEMORY */

    freeDataset(&dataset);

    printf("[MAIN] Dataset memory released.\n");

    return 0;
}
