#ifndef KIR_METAL_MSL_INCLUDE_H
#define KIR_METAL_MSL_INCLUDE_H

#import <Foundation/Foundation.h>

static inline void kir_metal_set_ns_error(NSError **out_error, NSString *msg) {
    if (out_error == NULL) return;
    *out_error = [NSError errorWithDomain:@"KirMetalInclude"
                                     code:1
                                 userInfo:@{ NSLocalizedDescriptionKey: msg ?: @"failed to expand MSL include" }];
}

static inline NSString *kir_metal_expand_msl_file(NSString *path,
                                                  NSMutableSet<NSString *> *active,
                                                  int depth,
                                                  NSError **out_error) {
    if (depth > 8) {
        kir_metal_set_ns_error(out_error,
                               [NSString stringWithFormat:@"MSL include depth exceeded at %@", path]);
        return nil;
    }
    NSString *canon = [[path stringByExpandingTildeInPath] stringByStandardizingPath];
    if ([active containsObject:canon]) {
        kir_metal_set_ns_error(out_error,
                               [NSString stringWithFormat:@"circular MSL include: %@", canon]);
        return nil;
    }
    NSString *body = [NSString stringWithContentsOfFile:canon
                                               encoding:NSUTF8StringEncoding
                                                  error:out_error];
    if (body == nil) {
        return nil;
    }
    if ([body rangeOfString:@"#include"].location == NSNotFound) {
        return body;
    }

    NSString *dir = [canon stringByDeletingLastPathComponent];
    [active addObject:canon];

    NSMutableString *out = [NSMutableString stringWithCapacity:body.length + 1024];
    NSArray<NSString *> *lines = [body componentsSeparatedByString:@"\n"];
    const NSUInteger n_lines = lines.count;
    for (NSUInteger i = 0; i < n_lines; i++) {
        NSString *line = lines[i];
        NSString *trim = [line stringByTrimmingCharactersInSet:
                          [NSCharacterSet whitespaceCharacterSet]];
        if ([trim hasPrefix:@"#"]) {
            NSString *after_hash = [[trim substringFromIndex:1]
                stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
            if ([after_hash hasPrefix:@"include"]) {
                NSString *rest = [[after_hash substringFromIndex:7]
                    stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
                if ([rest hasPrefix:@"\""]) {
                    NSRange close = [rest rangeOfString:@"\""
                                                options:0
                                                  range:NSMakeRange(1, rest.length - 1)];
                    if (close.location == NSNotFound || close.location == 1) {
                        [active removeObject:canon];
                        kir_metal_set_ns_error(out_error,
                                               [NSString stringWithFormat:@"malformed #include in %@:%lu",
                                                canon, (unsigned long)(i + 1)]);
                        return nil;
                    }
                    NSString *inc_name = [rest substringWithRange:NSMakeRange(1, close.location - 1)];
                    NSString *inc_path = [dir stringByAppendingPathComponent:inc_name];
                    NSString *expanded = kir_metal_expand_msl_file(inc_path, active, depth + 1, out_error);
                    if (expanded == nil) {
                        [active removeObject:canon];
                        return nil;
                    }
                    [out appendString:expanded];
                    if (![expanded hasSuffix:@"\n"]) [out appendString:@"\n"];
                    continue;
                }
            }
        }
        [out appendString:line];
        if (i + 1 < n_lines) [out appendString:@"\n"];
    }

    [active removeObject:canon];
    return out;
}

static inline NSString *kir_metal_load_msl_with_includes(NSString *path, NSError **out_error) {
    if (path == nil || path.length == 0) {
        kir_metal_set_ns_error(out_error, @"empty MSL path");
        return nil;
    }
    NSMutableSet<NSString *> *active = [NSMutableSet set];
    return kir_metal_expand_msl_file(path, active, 0, out_error);
}

#endif
