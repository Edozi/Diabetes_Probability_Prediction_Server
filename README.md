# Diabetes Prediction Server

### A Multithreaded k-Nearest Neighbors (k-NN) Prediction System in C

A POSIX-threads and TCP-socket based implementation for preprocessing a
diabetes dataset, evaluating a k-NN classifier through 10-fold
cross-validation, and serving interactive predictions to multiple
concurrent clients.
:::

------------------------------------------------------------------------

## Table of Contents

-   [Overview](#overview)
-   [Features](#features)
-   [System Architecture](#system-architecture)
-   [Dataset](#dataset)
-   [How the Prediction Works](#how-the-prediction-works)
-   [Concurrency and Threading](#concurrency-and-threading)
-   [Requirements](#requirements)
-   [Project Setup](#project-setup)
-   [Build and Run](#build-and-run)
-   [Connecting to the Server](#connecting-to-the-server)
-   [Example Client Session](#example-client-session)
-   [Configuration](#configuration)
-   [Output Files](#output-files)
-   [Error Handling and Resource
    Management](#error-handling-and-resource-management)
-   [Limitations and Notes](#limitations-and-notes)

------------------------------------------------------------------------

## Overview

This project implements a diabetes prediction server in **C** using the
**k-Nearest Neighbors (k-NN)** classification algorithm.

The application loads a diabetes dataset into memory, normalizes its
input features using min-max normalization, evaluates the classifier
with 10-fold cross-validation, and starts a TCP server. Clients can
connect through Telnet or another TCP terminal client, submit a value of
`k` and eight patient features, and receive a prediction based on the
nearest records in the dataset.

The server uses POSIX threads to support concurrent client sessions.
Each connected client is handled independently, allowing multiple users
to request predictions without waiting for other sessions to finish.

## Features

-   **CSV dataset loading:** Reads the dataset into RAM and validates
    its structure and values.
-   **Multithreaded preprocessing:** Uses eight POSIX threads to
    calculate feature minimums and maximums and normalize the eight
    input columns.
-   **Normalized dataset export:** Writes the normalized records to
    `diabetes_normalized.csv`.
-   **10-fold cross-validation:** Uses ten worker threads to evaluate
    the k-NN classifier, with one worker assigned to each fold.
-   **k-NN classification:** Calculates Euclidean distances and selects
    the `k` nearest records.
-   **Interactive TCP server:** Accepts patient data and returns
    prediction results over a TCP connection.
-   **Concurrent clients:** Creates a dedicated detached thread for each
    connected client.
-   **Input validation:** Checks integer and numeric input, `k` limits,
    and feature ranges.
-   **Resource management:** Handles socket closure, per-client memory,
    prediction buffers, and dataset cleanup on startup or server failure
    paths.

## System Architecture

The application follows this execution sequence:

``` text
                  +----------------------+
                  |       main()         |
                  +----------+-----------+
                             |
                             v
                  +----------------------+
                  | Load diabetes.csv    |
                  | into RAM             |
                  +----------+-----------+
                             |
                             v
                  +----------------------+
                  | Normalize features   |
                  | using 8 threads      |
                  +----------+-----------+
                             |
                             v
                  +----------------------+
                  | Export normalized    |
                  | dataset to CSV       |
                  +----------+-----------+
                             |
                             v
                  +----------------------+
                  | 10-fold cross-       |
                  | validation (10       |
                  | worker threads)      |
                  +----------+-----------+
                             |
                             v
                  +----------------------+
                  | Start TCP server     |
                  | on port 60000        |
                  +----------+-----------+
                             |
                 Accept client connections
                             |
             +---------------+---------------+
             |               |               |
             v               v               v
        +----------+    +----------+    +----------+
        | Client   |    | Client   |    | Client   |
        | thread 1 |    | thread 2 |    | thread 3 |
        +----------+    +----------+    +----------+
             |               |               |
             +---------------+---------------+
                             |
                             v
                  +----------------------+
                  | Shared read-only     |
                  | normalized dataset   |
                  +----------------------+
```

### Processing stages

1.  **Load:** Read and validate the CSV file.
2.  **Preprocess:** Calculate per-feature minimum and maximum values,
    then normalize the input features.
3.  **Export:** Save the normalized dataset for inspection.
4.  **Evaluate:** Run 10-fold cross-validation using the configured
    default `k`.
5.  **Serve:** Start the TCP server and handle each client in its own
    thread.

## Dataset

The application expects a CSV file named:

``` text
diabetes.csv
```

The expected header is:

``` csv
Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age,Outcome
```

The dataset contains:

  Column                       Description
  ---------------------------- ----------------------------
  `Pregnancies`                Number of pregnancies
  `Glucose`                    Glucose concentration
  `BloodPressure`              Diastolic blood pressure
  `SkinThickness`              Skin fold thickness
  `Insulin`                    Insulin level
  `BMI`                        Body mass index
  `DiabetesPedigreeFunction`   Diabetes pedigree function
  `Age`                        Age
  `Outcome`                    Target class: `0` or `1`

The first eight columns are input features. `Outcome` is the target
label and is **not normalized**.

The loader expects the dataset to use the stated column order and a
simple comma-separated numeric format. Place `diabetes.csv` in the
working directory from which the executable is launched.

## How the Prediction Works

### 1. Min-max normalization

Each input feature is normalized independently:

\[ x\_{`\text{normalized}`{=tex}} =
`\frac{x - x_{\min}}{x_{\max} - x_{\min}}`{=tex} \]

The minimum and maximum values are calculated from the dataset and
retained in memory. Incoming client values are normalized using those
same values.

If a feature has zero variance (`x_max == x_min`), its normalized value
is set to `0.0` to avoid division by zero.

### 2. Euclidean distance

For each dataset record, the server calculates the Euclidean distance
between the normalized client input and the normalized record:

\[ d(A,B) = `\sqrt{\sum_{j=1}^{8}(A_j-B_j)^2}`{=tex} \]

### 3. Selecting the nearest neighbors

The records are sorted by ascending distance. The first `k` records are
selected as the nearest neighbors.

### 4. Diabetes prediction

The application counts how many of the selected neighbors have
`Outcome == 1`.

The reported diabetes-neighbor percentage is:

\[ P = `\frac{C_{\text{diabetic}}}{k}`{=tex} `\times 100`{=tex} \]

where (C\_{`\text{diabetic}`{=tex}}) is the number of selected neighbors
whose outcome is `1`.

The classification rule is:

-   If at least half of the selected neighbors have `Outcome == 1`,
    predict class `1`.
-   Otherwise, predict class `0`.

The percentage is the proportion of diabetic records among the selected
neighbors. It is **not a clinically calibrated probability or a medical
diagnosis**.

## Concurrency and Threading

POSIX threads (`pthread`) are used in three stages.

  ------------------------------------------------------------------------
  Stage                                      Threads Responsibility
  --------------------- ---------------------------- ---------------------
  Feature preprocessing                            8 Each thread
                                                     calculates and
                                                     normalizes one input
                                                     feature

  Cross-validation                                10 Each thread evaluates
                                                     one held-out fold

  TCP client handling                        Dynamic Each connected client
                                                     receives an
                                                     independent thread
  ------------------------------------------------------------------------

### Preprocessing threads

Each preprocessing thread operates on a different feature column and
writes its own minimum and maximum values. The main thread joins all
preprocessing workers before using the normalized dataset.

### Cross-validation threads

Each worker evaluates a separate test fold. Workers read the shared
dataset and maintain their own neighbor buffer and result fields. The
main thread joins all workers before calculating the overall accuracy.

### Client-handling threads

The server's main thread accepts connections and creates a detached
client thread for each accepted socket. Each client thread handles its
own input, prediction, and connection lifecycle.

### Shared data and synchronization

The normalized dataset, feature bounds, and cross-validation accuracy
are shared as **read-only data** while the server is running.
Client-specific input buffers and neighbor arrays are private to each
client thread.

Consequently, the prediction workflow does not require a mutex or
semaphore to protect these shared values. Thread creation and joining
establish the required stage boundaries during preprocessing and
cross-validation. Each client thread owns and closes its own socket.

## Requirements

-   Linux or another POSIX-compatible operating system
-   GCC or a compatible C compiler
-   POSIX threads support
-   Telnet or Netcat for connecting to the TCP server
-   The `libm` math library

The project can be developed and tested on Debian or Ubuntu, including a
Linux virtual machine.

## Project Setup

Clone the repository:

``` bash
git clone <https://github.com/Edozi/Diabetes_Probability_Prediction_Server.git>
cd <REPOSITORY_DIRECTORY>
```

Place the dataset in the project directory:

``` text
project/
├── main.c
├── diabetes.csv
└── README.md
```

The program expects `diabetes.csv` in the current working directory when
it is launched.

## Build and Run

Compile the program:

``` bash
gcc -Wall -Wextra -Wpedantic -std=c11 -pthread main.c -o diabetes_knn -lm
```

Run the server:

``` bash
./diabetes_knn
```

On startup, the application loads and preprocesses the dataset, exports
the normalized data, performs cross-validation, and then starts
listening for client connections.

The server listens on:

``` text
Port: 60000
Address: 0.0.0.0 (all available network interfaces)
```

Keep the server terminal running while clients connect.

## Connecting to the Server

### Telnet

From another terminal on the same machine:

``` bash
telnet localhost 60000
```

If Telnet is not installed on Debian or Ubuntu:

``` bash
sudo apt update
sudo apt install telnet
```

### Netcat

Alternatively:

``` bash
nc localhost 60000
```

Netcat can be used as a simple TCP text client.

## Example Client Session

The following is an illustrative interaction. Actual feature bounds,
neighbor distances, records, and prediction results depend on the
dataset.

``` text
Welcome to the Diabetes Prediction Server!

Dataset records: 768
Cross-validation accuracy: <calculated accuracy>

Feature bounds:
Pregnancies                 [xmin, xmax]
Glucose                     [xmin, xmax]
BloodPressure               [xmin, xmax]
SkinThickness               [xmin, xmax]
Insulin                     [xmin, xmax]
BMI                         [xmin, xmax]
DiabetesPedigreeFunction    [xmin, xmax]
Age                         [xmin, xmax]

Enter k (1 - 768): 5

Enter Pregnancies: 2
Enter Glucose: 120
Enter BloodPressure: 70
Enter SkinThickness: 25
Enter Insulin: 80
Enter BMI: 28.5
Enter DiabetesPedigreeFunction: 0.5
Enter Age: 35

Normalized input vector:
...

Calculating 8D Euclidean distances across 768 records...

Nearest neighbors:
...

Diabetic neighbors: <count> / 5
Diabetes-neighbor percentage: <percentage>%

Do you want to perform another prediction? (y/N):
```

### Ending a client session

At the application's repeat prompt:

-   Enter `y` to perform another prediction.
-   Enter `n` or press Enter to finish the session.

With Telnet, you can also press `Ctrl + ]` to open the Telnet command
prompt, then enter:

``` text
quit
```

With Netcat, press `Ctrl + D` to close the connection.

Closing a client connection ends that client's session; it does not stop
the server or disconnect other clients.

## Configuration

The application uses global configuration variables in `main.c`:

  ----------------------------------------------------------------------------
  Variable                                       Default Purpose
  ------------------------- ---------------------------- ---------------------
  `PORT_NUMBER`                                  `60000` TCP listening port

  `MAX_SAMPLES`                                  `10000` Maximum dataset
                                                         records

  `MAX_FEATURES`                                   `100` Feature matrix row
                                                         capacity

  `STRING_BUFFER_LIMIT`                            `100` Input string buffer
                                                         limit

  `PREPROC_THREAD_LIMIT`                           `128` Maximum preprocessing
                                                         thread capacity

  `CV_FOLDS`                                        `10` Number of
                                                         cross-validation
                                                         folds

  `DEFAULT_K`                                        `5` `k` used during
                                                         cross-validation

  `DATASET_FEATURE_COUNT`                            `8` Number of input
                                                         features
  ----------------------------------------------------------------------------

The client can provide its own `k` value for prediction, subject to the
server's validation (`1 <= k <= N`).

## Output Files

After successful preprocessing, the application creates:

``` text
diabetes_normalized.csv
```

This file contains the normalized values of the eight input features and
the original `Outcome` column.

It includes the CSV header, so a dataset containing 768 records should
produce 769 lines:

``` bash
wc -l diabetes_normalized.csv
```

Inspect the first few rows:

``` bash
head -n 5 diabetes_normalized.csv
```

## Error Handling and Resource Management

The implementation includes checks for common failure conditions,
including:

-   Missing or unreadable dataset files
-   Invalid CSV headers and malformed rows
-   Dataset capacity limits
-   Memory allocation failures
-   Thread creation and joining failures
-   Socket creation, binding, listening, and accepting failures
-   Invalid, empty, non-numeric, or out-of-range client input
-   Client disconnections and oversized input lines
-   Zero-variance features during normalization

Client threads close their own client sockets and release their
per-client allocations when their sessions end. The shared dataset
remains allocated for the lifetime of the server so that active client
threads can safely read it.

## Limitations and Notes

-   This project is an educational implementation of k-NN, POSIX
    threading, and TCP client-server communication.
-   The reported neighbor percentage should not be interpreted as a
    medical probability, diagnosis, or substitute for professional
    medical advice.
-   The normalization bounds are calculated from the complete dataset
    before cross-validation. For a rigorous machine-learning evaluation,
    normalization parameters should instead be calculated using only
    each training fold and then applied to its held-out fold. The
    current sequence follows the preprocessing workflow implemented for
    this assignment.
-   The server is designed to remain running while it accepts clients.
    Stop the server process from its terminal when testing is complete.

------------------------------------------------------------------------

**Operating Systems Project**
*Implemented in C using POSIX Threads and TCP Sockets.*

