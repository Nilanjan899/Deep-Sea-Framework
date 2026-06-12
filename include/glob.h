#ifndef GLOB_H
#define GLOB_H

// Return a list of file paths inside a directory.
// Caller must free the returned array and each string.
char **list_files(const char *dirpath, int *count);

#endif
