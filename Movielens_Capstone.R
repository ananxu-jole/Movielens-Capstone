# MovieLens Capstone - Anyi Xu

# Setup chunk used in R Markdown
# knitr::opts_chunk$set(echo = TRUE, warning = FALSE, message = FALSE)

# Create edx and final_holdout_test sets
# Load libraries
if(!require(tidyverse)) install.packages("tidyverse", repos = "http://cran.us.r-project.org")
if(!require(caret)) install.packages("caret", repos = "http://cran.us.r-project.org")

library(tidyverse)
library(caret)
options(timeout = 120)

# Download dataset
dl <- "ml-10M100K.zip"
if(!file.exists(dl))
  download.file("https://files.grouplens.org/datasets/movielens/ml-10m.zip", dl)

# Data preparation
ratings_file <- "ml-10M100K/ratings.dat"
if(!file.exists(ratings_file))
  unzip(dl, ratings_file)

movies_file <- "ml-10M100K/movies.dat"
if(!file.exists(movies_file))
  unzip(dl, movies_file)

ratings <- as.data.frame(str_split(read_lines(ratings_file), fixed("::"), simplify = TRUE),
                         stringsAsFactors = FALSE)
colnames(ratings) <- c("userId", "movieId", "rating", "timestamp")
ratings <- ratings %>%
  mutate(userId = as.integer(userId),
         movieId = as.integer(movieId),
         rating = as.numeric(rating),
         timestamp = as.integer(timestamp))

movies <- as.data.frame(str_split(read_lines(movies_file), fixed("::"), simplify = TRUE),
                        stringsAsFactors = FALSE)
colnames(movies) <- c("movieId", "title", "genres")
movies <- movies %>%
  mutate(movieId = as.integer(movieId))

movielens <- left_join(ratings, movies, by = "movieId")

set.seed(1, sample.kind="Rounding")

test_index <- createDataPartition(y = movielens$rating, times = 1, p = 0.1, list = FALSE)
edx <- movielens[-test_index,]
temp <- movielens[test_index,]

final_holdout_test <- temp %>% 
  semi_join(edx, by = "movieId") %>%
  semi_join(edx, by = "userId")

removed <- anti_join(temp, final_holdout_test)
edx <- rbind(edx, removed)

rm(dl, ratings, movies, test_index, temp, movielens, removed)

# Model 1
mu <- mean(edx$rating)

Model_1_rmse <- RMSE(mu, edx$rating)
Model_1_rmse

# Model 2
movie_effect <- edx %>% 
  group_by(movieId) %>% 
  summarise(movie_bias = mean(rating - mu), .groups = "drop")

Model_2_mutated <- edx %>% 
  left_join(movie_effect, by = "movieId") %>% 
  mutate(pred_rating = mu + movie_bias)

Model_2_rmse <- RMSE(Model_2_mutated$pred_rating, Model_2_mutated$rating)
Model_2_rmse

# Model 3
edx_addMovieEffect <- edx %>% 
  left_join(movie_effect, by = "movieId")

user_effect <- edx_addMovieEffect %>% 
  group_by(userId) %>% 
  summarise(user_bias = mean(rating - mu - movie_bias), .groups = "drop")

Model_3_mutated <- edx_addMovieEffect %>% 
  left_join(user_effect, by = "userId") %>% 
  mutate(pred_rating = mu + movie_bias + user_bias)

Model_3_rmse <- RMSE(Model_3_mutated$pred_rating, Model_3_mutated$rating)
Model_3_rmse

# Model 4
lambdas <- seq(0, 10, 0.25)

rmse_lambdas <- sapply(lambdas, function(l){
  movie_bias <- edx %>%
    group_by(movieId) %>%
    summarise(b_i = sum(rating - mu)/(n() + l), .groups = "drop")
  user_bias <- edx %>%
    left_join(movie_bias, by = "movieId") %>%
    group_by(userId) %>%
    summarise(b_u = sum(rating - mu - b_i)/(n() + l), .groups = "drop")
  predicted <- edx %>%
    left_join(movie_bias, by = "movieId") %>%
    left_join(user_bias, by = "userId") %>%
    mutate(pred = mu + b_i + b_u) %>%
    pull(pred)
  RMSE(predicted, edx$rating)})

best_lambda <- lambdas[which.min(rmse_lambdas)]
best_lambda

l <- best_lambda

movie_effect_reg <- edx %>% 
  group_by(movieId) %>% 
  summarise(movie_bias = sum(rating - mu) / (n() + l), .groups = "drop")

edx_addMovieEffect_reg <- edx %>% 
  left_join(movie_effect_reg, by = "movieId")

user_effect_reg <- edx_addMovieEffect_reg %>%
  group_by(userId) %>%
  summarise(user_bias = sum(rating - mu - movie_bias) / (n() + l), .groups = "drop")

Model_4_mutated <- edx_addMovieEffect_reg %>%
  left_join(user_effect_reg, by = "userId") %>%
  mutate(pred_rating = mu + movie_bias + user_bias)

Model_4_rmse <- RMSE(Model_4_mutated$pred_rating, Model_4_mutated$rating)
Model_4_rmse

# Model 5
edx_genres <- edx %>% separate_rows(genres, sep = "\\|")

genre_effect_reg <- edx_genres %>%
  left_join(movie_effect_reg, by = "movieId") %>%
  left_join(user_effect_reg, by = "userId") %>%
  group_by(genres) %>%
  summarise(genre_bias = sum(rating - mu - movie_bias - user_bias) / (n() + l), .groups = "drop")

movie_genre_comp <- edx %>%
  distinct(movieId, genres) %>%
  separate_rows(genres, sep = "\\|") %>%
  left_join(genre_effect_reg, by = "genres") %>%
  group_by(movieId) %>%
  summarise(genre_comp = mean(genre_bias, na.rm = TRUE), .groups = "drop")

Model_5_mutated <- edx %>%
  left_join(movie_effect_reg, by = "movieId") %>%
  left_join(user_effect_reg, by = "userId") %>%
  left_join(movie_genre_comp, by = "movieId") %>%
  mutate(genre_comp = ifelse(is.na(genre_comp), 0, genre_comp),
         pred_rating = mu + movie_bias + user_bias + genre_comp)

Model_5_rmse <- RMSE(Model_5_mutated$pred_rating, Model_5_mutated$rating)
Model_5_rmse

# Model 6
edx_time <- edx %>%
  mutate(rating_date = as.Date(as.POSIXct(timestamp, origin = "1970-01-01")),
         time_bin = format(rating_date, "%Y-%m"))

rating_time_comp <- edx_time %>%
  left_join(movie_effect_reg, by = "movieId") %>%
  left_join(user_effect_reg, by = "userId") %>%
  left_join(movie_genre_comp, by = "movieId") %>%
  mutate(movie_bias = ifelse(is.na(movie_bias), 0, movie_bias),
         user_bias = ifelse(is.na(user_bias), 0, user_bias),
         genre_comp = ifelse(is.na(genre_comp), 0, genre_comp),
         residual = rating - mu - movie_bias - user_bias - genre_comp)

time_effect_reg <- rating_time_comp %>%
  group_by(time_bin) %>%
  summarise(time_bias = sum(residual) / (n() + l), .groups = "drop")

Model_6_mutated <- rating_time_comp %>%
  left_join(time_effect_reg, by = "time_bin") %>%
  mutate(time_bias = ifelse(is.na(time_bias), 0, time_bias),
         pred_rating = mu + movie_bias + user_bias + genre_comp + time_bias)

Model_6_rmse <- RMSE(Model_6_mutated$pred_rating, Model_6_mutated$rating)
Model_6_rmse

# Model 7
l <- best_lambda

edx_user_genres <- edx %>%
  select(userId, movieId, rating, genres) %>%
  separate_rows(genres, sep = "\\|")

edx_user_genres_resid <- edx_user_genres %>%
  left_join(movie_effect_reg, by = "movieId") %>%
  left_join(user_effect_reg, by = "userId") %>%
  mutate(movie_bias = ifelse(is.na(movie_bias), 0, movie_bias),
         user_bias  = ifelse(is.na(user_bias), 0, user_bias),
         residual = rating - mu - movie_bias - user_bias)

user_genre_effect_reg <- edx_user_genres_resid %>%
  group_by(userId, genres) %>%
  summarise(user_genre_bias = sum(residual) / (n() + l), .groups = "drop")

user_movie_genre_comp <- edx %>%
  select(userId, movieId, genres) %>%
  distinct() %>%
  separate_rows(genres, sep = "\\|") %>%
  left_join(user_genre_effect_reg, by = c("userId", "genres")) %>%
  group_by(userId, movieId) %>%
  summarise(user_genre_comp = mean(user_genre_bias, na.rm = TRUE), .groups = "drop")

Model_7_mutated <- edx %>%
  left_join(movie_effect_reg, by = "movieId") %>%
  left_join(user_effect_reg, by = "userId") %>%
  left_join(user_movie_genre_comp, by = c("userId", "movieId")) %>%
  mutate(user_genre_comp = ifelse(is.na(user_genre_comp), 0, user_genre_comp),
         pred_rating = mu + movie_bias + user_bias + user_genre_comp)

Model_7_rmse <- RMSE(Model_7_mutated$pred_rating, Model_7_mutated$rating)
Model_7_rmse

# Holdout evaluation
holdout_user_movie_genre_comp <- final_holdout_test %>%
  select(userId, movieId, genres) %>%
  distinct() %>%
  separate_rows(genres, sep = "\\|") %>%
  left_join(user_genre_effect_reg, by = c("userId", "genres")) %>%
  group_by(userId, movieId) %>%
  summarise(user_genre_comp = mean(user_genre_bias, na.rm = TRUE), .groups = "drop")

Holdout_Test_rmse <- final_holdout_test %>%
  left_join(movie_effect_reg, by = "movieId") %>%
  left_join(user_effect_reg, by = "userId") %>%
  left_join(holdout_user_movie_genre_comp, by = c("userId", "movieId")) %>%
  mutate(movie_bias = ifelse(is.na(movie_bias), 0, movie_bias),
         user_bias = ifelse(is.na(user_bias), 0, user_bias),
         user_genre_comp = ifelse(is.na(user_genre_comp), 0, user_genre_comp),
         pred = mu + movie_bias + user_bias + user_genre_comp) %>%
  summarise(rmse = RMSE(rating, pred)) %>%
  pull(rmse)

Holdout_Test_rmse

#Visualization
rmse_results <- data.frame(
  Model = c("Model 1", "Model 2", "Model 3", "Model 4", "Model 5", "Model 6", "Model 7"),
  RMSE = c(Model_1_rmse,
           Model_2_rmse,
           Model_3_rmse,
           Model_4_rmse,
           Model_5_rmse,
           Model_6_rmse,
           Model_7_rmse))

rmse_results

library(ggplot2)

ggplot(rmse_results, aes(x = Model, y = RMSE)) + 
  geom_col(fill = "steelblue") + 
  geom_text(aes(label = round(RMSE, 6)), vjust = -0.8) + 
  theme_minimal() +
  ggtitle("RMSE Comparison Across Models")

lambda_results <- data.frame(Lambda = lambdas, RMSE = rmse_lambdas)

ggplot(lambda_results, aes(x = Lambda, y = RMSE)) +
  geom_line(color = "pink") + 
  geom_point() +
  geom_vline(xintercept = best_lambda, linetype = "dashed") +
  theme_minimal() +
  ggtitle("Regularization Strength (Lambda) vs RMSE")

ggplot(user_effect_reg, aes(x = user_bias)) +
  geom_histogram(bins = 50, fill = "darkgreen") +
  geom_vline(xintercept = 0, linetype = "dashed") +
  theme_minimal() +
  labs(title = "Distribution of User Bias", x = "User Bias", y = "Number of Users")

genre_avg <- edx %>%
  select(userId, rating, genres) %>%
  separate_rows(genres, sep = "\\|") %>%
  group_by(genres) %>%
  summarise(avg_rating = mean(rating), n = n()) %>%
  arrange(desc(avg_rating))

ggplot(genre_avg, aes(x = reorder(genres, avg_rating), y = avg_rating)) +
  geom_col(fill = "purple") +
  coord_flip() +
  theme_minimal() +
  labs (title = "Average Rating by Genre", x = "Genre", y = "Average Rating")
